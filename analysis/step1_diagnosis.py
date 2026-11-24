"""step1_diagnosis: referral diagnosis — threshold problem or ordering problem (pre-registered: results/step1_diagnosis/README_prereg_frozen.md).
CPU only, threads 1, saved scores only.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/step1_diagnosis.py run [--procs 40]
  ... synthetic --out <scratch> [--nboot 200]   (random scores, real labels/splits/draws; results discarded)

Public sites: public_sites task1/per_image (public_sites_v1 units, per_image_lesion image weights, public_sites_v1 unit counts).
NMC: nmc stage 2 (build_set draws, patient weights, unit resampling), sets main / sens1 / sens3.
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import glob
import json
import os
import sys
import warnings
import zlib
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = PROJ_ROOT
import lib_public as PUB  # noqa: E402
import rq3_nmc as NMCA  # noqa: E402
import nmc_common as NMC  # noqa: E402

OUT = DR_OUT + '/results/step1_diagnosis'
PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
PREREG_SHA = '8d19d21c7cbbbd42b8f20cb6c3ed98ddc0cdf13d710da4f75f7871a350e297f1'
PER_IMAGE = DR_OUT + '/results/public_sites/task1/per_image'
GDR5 = ['APTOS', 'DEEPDR', 'IDRID', 'MESSIDOR', 'RLDR']
KLAB = ['k5', 'k10', 'k20']
SCORES = ['E', 'P2']
RULES = ['main', 'aux']
N_AUX = 200
SEED = 20261012
G = dict(B=2000, synthetic=False, out=OUT)


# ------------------------------------------------------------------ core statistics
def spec85(score, pos, W):
    """Max specificity among thresholds with sensitivity >= 0.85 (refer if score >= t). W (R, n) integer weights.
    -> (R,) float (nan if a class has zero weight)."""
    W = np.asarray(W, np.int64)
    ps = score[pos]
    o = np.argsort(-ps, kind='mergesort')
    cw = np.cumsum(W[:, pos][:, o], 1)
    tot = cw[:, -1] if cw.shape[1] else np.zeros(W.shape[0], np.int64)
    k = (cw * 100 >= 85 * tot[:, None]).argmax(1) if cw.shape[1] else np.zeros(W.shape[0], int)
    t = ps[o][k] if len(ps) else np.full(W.shape[0], np.nan)
    ns = score[~pos]
    o2 = np.argsort(ns, kind='mergesort')
    cn = np.cumsum(W[:, ~pos][:, o2], 1)
    totn = cn[:, -1] if cn.shape[1] else np.zeros(W.shape[0], np.int64)
    idx = np.searchsorted(ns[o2], t, side='left')
    below = np.where(idx > 0, cn[np.arange(W.shape[0]), np.maximum(idx - 1, 0)], 0) if cn.shape[1] else 0
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where((tot > 0) & (totn > 0), below / totn, np.nan)


def best_rbacc(score, pos, W):
    """O: max referral bAcc over single thresholds (refer if score >= t), per row of W."""
    W = np.asarray(W, np.float64)
    o = np.argsort(-score, kind='mergesort')
    s = score[o]
    end = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]          # last index of each tie group
    cp = np.cumsum(W[:, o] * pos[o], 1)[:, end]
    cn = np.cumsum(W[:, o] * ~pos[o], 1)[:, end]
    tp, tn = cp[:, -1:], cn[:, -1:]
    with np.errstate(invalid='ignore', divide='ignore'):
        b = (cp / tp + (tn - cn) / tn) / 2
        return np.maximum(np.nanmax(b, 1), 0.5)


def wsensspec(refer, pos, W):
    """refer (U, n) bool -> sens, spec (R, U)."""
    W = np.asarray(W, np.float32)
    a = W @ (refer & pos).T.astype(np.float32)
    b = W @ (~refer & ~pos).T.astype(np.float32)
    P = W @ pos.astype(np.float32)
    N = W @ (~pos).astype(np.float32)
    with np.errstate(invalid='ignore', divide='ignore'):
        return a / P[:, None], b / N[:, None]


def t0_thr(p2, pos):
    v = np.sort(p2[pos])[::-1]
    if len(v) == 0:
        return -np.inf
    return v[-(-85 * len(v) // 100) - 1]


def counts_from_index(R, U):
    return np.vstack([np.ones((1, U))] + [np.bincount(r, minlength=U)[None, :] for r in R]).astype(np.float64)


def aux_reach(score, pos, rng):
    n = len(score)
    W = np.stack([np.bincount(r, minlength=n) for r in rng.integers(0, n, (N_AUX, n))])
    v = spec85(score, pos, W)
    if not np.isfinite(v).any():
        return np.nan
    return float(np.nanpercentile(v, 5)) >= 0.825


# ------------------------------------------------------------------ one (model, target) job
def job_core(y_pos, scores, refer0, P2, W1, units, W2, cvec, aux_seed):
    """Shared by public and NMC. scores: {'E': .., 'P2': ..}. units: {label: list of (cal idx, eval key, aux key)},
    eval sets given as dict key -> bool mask. Returns task-1 reps and task-2 aggregated count arrays."""
    pos = y_pos
    t1 = {}
    s_, p_ = wsensspec(refer0[None, :], pos, W1)
    t1['locked_sens'], t1['locked_spec'] = s_[:, 0], p_[:, 0]
    t1['locked_rbacc'] = (s_[:, 0] + p_[:, 0]) / 2
    for sc, v in scores.items():
        t1[f'spec_at_sens85|{sc}'] = spec85(v, pos, W1)
        t1[f'O_rbacc|{sc}'] = best_rbacc(v, pos, W1)
        t1[f'O_minus_locked|{sc}'] = t1[f'O_rbacc|{sc}'] - t1['locked_rbacc']
    t2, info = {}, {}
    tcache = {}

    def truth_of(sc, ek, m):
        if (sc, ek) not in tcache:                                  # 1 = order problem, 0 = reachable, nan = undefined
            v = spec85(scores[sc][m], pos[m], W2[:, m])
            tcache[(sc, ek)] = np.where(np.isnan(v), np.nan, (v < 0.825).astype(float))
        return tcache[(sc, ek)]
    for lab, (ulist, evals) in units.items():
        c = cvec[lab]                                               # (B+1, U) unit counts
        U = len(ulist)
        truth = {sc: {k: truth_of(sc, k, m) for k, m in evals.items()} for sc in scores}
        # T0 success per unit per replicate
        refer = np.zeros((U, len(pos)), bool)
        evm = np.zeros((U, len(pos)), bool)
        judge = {(sc, r): np.full(U, np.nan) for sc in scores for r in RULES}
        for ui, (cal, ek, ak) in enumerate(ulist):
            evm[ui] = evals[ek]
            refer[ui] = P2 >= t0_thr(P2[cal], pos[cal])
            if not (pos[cal].any() and (~pos[cal]).any()):
                continue
            for sc, v in scores.items():
                judge[(sc, 'main')][ui] = float(spec85(v[cal], pos[cal], np.ones((1, len(cal)), int))[0] < 0.825)
                r = aux_reach(v[cal], pos[cal], np.random.default_rng(aux_seed(ak)))
                judge[(sc, 'aux')][ui] = np.nan if r is np.nan else float(not r)
        Wf = np.asarray(W2, np.float32)
        a = Wf @ (refer & evm & pos).T.astype(np.float32)
        b = Wf @ (~refer & evm & ~pos).T.astype(np.float32)
        P = Wf @ (evm & pos).T.astype(np.float32)
        N = Wf @ (evm & ~pos).T.astype(np.float32)
        with np.errstate(invalid='ignore', divide='ignore'):
            t0ok = ((a / P > 0.85) & (b / N > 0.825)).astype(float)       # (B+1, U)
        for (sc, r), jd in judge.items():
            ok = np.isfinite(jd)
            tr = np.stack([truth[sc][ek] for _, ek, _ in ulist], 1)       # (B+1, U) order-truth
            tv = np.isfinite(tr)
            tr = np.where(tv, tr, 0.0)
            jo = np.where(ok, jd, 0.0)[None, :] * tv
            jr = np.where(ok, 1 - jd, 0.0)[None, :] * tv
            arr = np.stack([(c * jo * tr).sum(1), (c * jo * (1 - tr)).sum(1), (c * jr * tr).sum(1),
                            (c * jr * (1 - tr)).sum(1),
                            (c * jr * t0ok).sum(1), (c * jr).sum(1), (c * jo * t0ok).sum(1), (c * jo).sum(1)], 1)
            t2[(lab, sc, r)] = arr.astype(np.float32)                    # (B+1, 8)
            info[(lab, sc, r)] = dict(n_units=U, n_unjudgeable=int((~ok).sum()))
    return {k: v.astype(np.float32) for k, v in t1.items()}, t2, info


def public_job(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    s, bb, hd, src, t = meta['job']
    y = z['y'].astype(int)
    pos = y >= 2
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(path.encode()))
        E = np.clip(y + rng.normal(0, 1.0, len(y)), 0, 4)
        P2 = 1 / (1 + np.exp(-(E - 1.6) * 2))
        pred0 = np.clip(np.rint(E + rng.normal(0, 0.4, len(y))), 0, 4)
    else:
        E = z['score_E'].astype(np.float64)
        P2 = PUB.p2(z['probs_pre'])
        pred0 = z['pred_M0'][0]
    W = PUB.img_weights(meta)                                       # (B+1, n), per_image_lesion seed
    if W.shape[0] != G['B'] + 1:
        W = W[:G['B'] + 1]
    code, di = meta['set_code'], meta['dom_idx']
    units, cvec = {}, {}
    ls = PUB.lsets_of(meta)
    for lab in KLAB:
        ul = [(rep, li) for rep, li in PUB.units(meta, lab)]
        evals = {rep: z['eval_mask'][rep] for rep in range(meta['n_split'])}
        lst = []
        for rep, li in ul:
            cal = PUB.labelled_items(z, meta, rep, li)
            lst.append((cal, rep, (code, di, rep, PUB.LIDX[lab], ls[li][1])))
        units[lab] = (lst, evals)
        cvec[lab] = PUB.unit_counts(len(ul), code, di, lab)[:G['B'] + 1]
    t1, t2, info = job_core(pos, {'E': E, 'P2': P2}, pred0 >= 2, P2, W, units, W, cvec,
                            lambda k: [SEED, 1, *k])
    m = dict(setting=s, backbone=bb, head=hd, source=src, target=t, set='-', fgadr_trained=src == 'FGADR')
    return m, t1, t2, info


def nmc_job(args):
    mi, s = args
    m = NMCA.model_list()[mi]
    sd = G['setd'][s]
    E_all, P2_all, pred0_all = NMCA.load_scores(m['run'], G['data'])
    ix = sd['idx']
    E, P2, pred0, y = E_all[ix], P2_all[ix], pred0_all[ix], sd['y']
    pos = y >= 2
    units, cvec = {}, {}
    for lab in KLAB:
        U = sd['units'][lab]
        evals = {k: None for k in range(NMCA.N_SPLIT)}
        for u in U:
            evals[u['split']] = u['ev']
        evals = {k: v for k, v in evals.items() if v is not None}
        units[lab] = ([(u['cal'], u['split'], (NMCA.SETC[s], u['split'], NMCA.LCODE[lab], u['draw'])) for u in U], evals)
        cvec[lab] = counts_from_index(sd['R'][lab], len(U))
    t1, t2, info = job_core(pos, {'E': E, 'P2': P2}, pred0 >= 2, P2, sd['W1'], units, sd['W2'], cvec,
                            lambda k: [SEED, 2, *k])
    mm = dict(setting=m['setting'], backbone=m['backbone'], head=m['head'], source=m['source'], target='NMC', set=s,
              fgadr_trained=m['fgadr'])
    return mm, t1, t2, info


def run_any(job):
    return public_job(job) if isinstance(job, str) else nmc_job(job)


# ------------------------------------------------------------------ jobs and aggregation
def public_paths():
    out = []
    for p in sorted(glob.glob(os.path.join(PER_IMAGE, '*.npz'))):
        s, bb, hd, src, t = os.path.basename(p)[:-4].split('__')
        if t == 'DDRs':
            continue
        if s == 'S3' and t != 'DDR':
            continue
        out.append(p)
    return out


def subsets(m):
    if m['setting'] == 'S1':
        return ['with FGADR-trained'] + ([] if m['fgadr_trained'] else ['without FGADR-trained'])
    return ['lodo mean' if m['setting'] == 'S2' else 'all6']


def ci(r):
    r = r[np.isfinite(r)]
    return (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if len(r) else (np.nan, np.nan)


def category(sens, spec, s85):
    if not np.isfinite(s85):
        return 'not estimable'
    if sens > 0.85 and spec > 0.825:
        return 'target met'
    return 'threshold problem' if s85 >= 0.825 else 'ordering problem'


def site_rows(res):
    rows = []
    groups = {}
    for i, (m, t1, _, _) in enumerate(res):
        for sc in SCORES:
            sens, spec = t1['locked_sens'], t1['locked_spec']
            s85 = t1[f'spec_at_sens85|{sc}']
            lo, hi = ci(s85[1:])
            cat = category(sens[0], spec[0], s85[0])
            r = dict(model_type=m['setting'], backbone=m['backbone'], head=m['head'], train_site_or_heldout=m['source'],
                     target=m['target'], set=m['set'], score=sc, level='model', n_models=1, fgadr_flag=m['fgadr_trained'],
                     category=cat, boundary=bool(lo <= 0.825 <= hi), ci_type=CI_T[m['target'] == 'NMC'])
            for k in ('locked_sens', 'locked_spec', 'locked_rbacc', f'spec_at_sens85|{sc}', f'O_rbacc|{sc}',
                      f'O_minus_locked|{sc}'):
                lo_, hi_ = ci(t1[k][1:])
                rows.append(dict(r, metric=k.split('|')[0], estimate=float(t1[k][0]), lo=lo_, hi=hi_))
        for sub in subsets(m):
            groups.setdefault((m['setting'], m['backbone'], m['head'], sub, m['target'], m['set']), []).append(i)
    for g, ids in groups.items():
        for sc in SCORES:
            mean = {k: np.nanmean(np.stack([res[i][1][k] for i in ids]), 0)
                    for k in ('locked_sens', 'locked_spec', 'locked_rbacc', f'spec_at_sens85|{sc}', f'O_rbacc|{sc}',
                              f'O_minus_locked|{sc}')}
            s85 = mean[f'spec_at_sens85|{sc}']
            lo, hi = ci(s85[1:])
            cats = [category(res[i][1]['locked_sens'][0], res[i][1]['locked_spec'][0], res[i][1][f'spec_at_sens85|{sc}'][0])
                    for i in ids]
            r = dict(model_type=g[0], backbone=g[1], head=g[2], train_site_or_heldout=g[3], target=g[4], set=g[5], score=sc,
                     level='group', n_models=len(ids), fgadr_flag=g[3],
                     category=category(mean['locked_sens'][0], mean['locked_spec'][0], s85[0]),
                     boundary=bool(lo <= 0.825 <= hi), ci_type=CI_T[g[4] == 'NMC'],
                     n_model_target_met=cats.count('target met'), n_model_threshold=cats.count('threshold problem'),
                     n_model_order=cats.count('ordering problem'))
            for k, v in mean.items():
                lo_, hi_ = ci(v[1:])
                rows.append(dict(r, metric=k.split('|')[0], estimate=float(v[0]), lo=lo_, hi=hi_))
    return rows


CI_T = {False: 'image_bootstrap', True: 'patient_bootstrap'}


def tgroups(m):
    t = m['target']
    out = [t]
    if t in GDR5 or t == 'DDR':
        out.append('public (without FGADR)')
    return out


def fewlabel_rows(res):
    acc, info = {}, {}
    for m, _, t2, inf in res:
        for sub in subsets(m):
            for tg in tgroups(m):
                for (lab, sc, r), arr in t2.items():
                    key = (m['setting'], m['backbone'], m['head'], sub, tg, m['set'], lab, sc, r)
                    acc[key] = acc.get(key, 0) + arr.astype(np.float64)
                    d = info.setdefault(key, dict(n_jobs=0, n_units=0, n_unjudgeable=0))
                    d['n_jobs'] += 1
                    d['n_units'] += inf[(lab, sc, r)]['n_units']
                    d['n_unjudgeable'] += inf[(lab, sc, r)]['n_unjudgeable']
    rows = []
    for key, a in acc.items():
        oo, orr, ro, rr, t0rs, t0rt, t0os, t0ot = a.T
        with np.errstate(invalid='ignore', divide='ignore'):
            sens = oo / (oo + ro)
            spec = rr / (rr + orr)
            bacc = (sens + spec) / 2
            base = (oo + ro) / (oo + orr + ro + rr)
            t0_reach = t0rs / t0rt
            t0_order = t0os / t0ot
        base0 = base[0]
        lo, hi = ci(bacc[1:])
        if not np.isfinite(base0) or max(base0, 1 - base0) >= 0.9:
            v = 'withheld (skewed base rate)'
        elif not np.isfinite(lo):
            v = 'not estimable'
        else:
            v = 'diagnosable in advance with few labels' if lo > 0.5 else 'not diagnosable in advance'
        s, bb, hd, sub, tg, st, lab, sc, r = key
        base_r = dict(model_type=s, backbone=bb, head=hd, train_site_or_heldout=sub, target=tg, set=st, label_amount=lab,
                      score=sc, rule=r, method='few-label diagnosis', level='group', fgadr_flag=sub,
                      ci_type='split_inclusive_patient' if tg == 'NMC' else 'split_inclusive',
                      n_units_order_pred_order_truth=round(float(oo[0]), 3), n_units_order_pred_reach_truth=round(float(orr[0]), 3),
                      n_units_reach_pred_order_truth=round(float(ro[0]), 3), n_units_reach_pred_reach_truth=round(float(rr[0]), 3),
                      verdict=v, **info[key])
        for name, x in (('sens_order', sens), ('spec_reach', spec), ('bacc', bacc), ('base_rate_order', base),
                        ('t0_success_if_pred_reach', t0_reach), ('t0_success_if_pred_order', t0_order)):
            lo_, hi_ = ci(x[1:])
            rows.append(dict(base_r, metric=name, estimate=float(x[0]), lo=lo_, hi=hi_))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--procs', type=int, default=40)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--nboot', type=int, default=2000)
    ap.add_argument('--limit', type=int, default=0, help='synthetic only: number of public jobs')
    a = ap.parse_args()
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert NMC.sha(PREREG) == PREREG_SHA, 'pre-registration changed'
    if a.stage == 'synthetic':
        assert not a.out.startswith(OUT)
        G.update(synthetic=True, B=a.nboot, out=a.out)
        NMCA.G.update(synthetic=True, B=a.nboot)
    else:
        assert a.out == OUT and a.nboot == 2000 and a.limit == 0
    os.makedirs(G['out'], exist_ok=True)
    if not G['synthetic']:
        for t in ('task1', 'task2'):
            p = os.path.join(OUT, t, 'ran.json')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            assert not os.path.exists(p), f'{p} exists: already ran once'
            json.dump(dict(start=NMC.now(), prereg_sha256=PREREG_SHA, argv=sys.argv), open(p, 'w'))
    t0 = NMC.now()
    data = NMCA.load_data()
    NMCA.G['data'] = data
    G['data'] = data
    G['setd'] = {s: NMCA.build_set(s, data) for s in NMCA.SETS}
    pub = public_paths()
    if a.limit:
        pub = pub[:a.limit]
    jobs = pub + [(mi, s) for mi in range(57) for s in NMCA.SETS]
    with Pool(a.procs) as pool:
        res = pool.map(run_any, jobs, chunksize=1)
    NMC.write_csv(os.path.join(G['out'], 'diag_site.csv'), site_rows(res))
    NMC.write_csv(os.path.join(G['out'], 'diag_fewlabel.csv'), fewlabel_rows(res))
    info = dict(start=t0, end=NMC.now(), prereg_sha256=PREREG_SHA, script_sha256=NMC.sha(os.path.abspath(__file__)),
                n_public_jobs=len(pub), n_nmc_jobs=57 * 3, B=G['B'], synthetic=G['synthetic'],
                unjudgeable={f'{m["setting"]}|{m["backbone"]}|{m["head"]}|{m["source"]}|{m["target"]}|{m["set"]}':
                             {f'{k[0]}|{k[1]}|{k[2]}': v['n_unjudgeable'] for k, v in inf.items() if v['n_unjudgeable']}
                             for m, _, _, inf in res if any(v['n_unjudgeable'] for v in inf.values())})
    json.dump(info, open(os.path.join(G['out'], 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in info.items() if k != 'unjudgeable'}, indent=1), 'unjudgeable jobs', len(info['unjudgeable']))


if __name__ == '__main__':
    main()
