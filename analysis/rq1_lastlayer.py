"""lastlayer: last-layer retraining (lastlayer_pilot main head) on every unseen public site + NMC at a matched amount N
(pre-registered: results/lastlayer/README_prereg_frozen.md). CPU only, threads 1, saved features only.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq1_lastlayer.py run [--procs 40]
  ... synthetic --out <scratch> [--nboot 200] [--limit 6]   (random features/scores; results discarded)

Public features come from the public_sites_v1 loader (public_v1_common.load with the public_sites model list), the same arrays and order as
public_sites task1/per_image after exclusions. Heads, CV, thresholds and evaluation are lastlayer_pilot lastlayer.py functions unchanged.
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import csv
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
import nmc_common as NMC  # noqa: E402
import rq3_nmc as NMCA  # noqa: E402
import step1_diagnosis as DIAG  # noqa: E402
import rq1_lastlayer_pilot as LLP  # noqa: E402

OUT = DR_OUT + '/results/lastlayer'
PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
PREREG_SHA = '086a190e28513070affd3babb8bf94fa3e4ba620f7a0bd5155a472d3f56971fd'
CFG = os.path.join(REPO, 'analysis', 'config_models.json')
DIAG_SITE = DR_OUT + '/results/step1_diagnosis/diag_site.csv'
LASTLAYER_PILOT_NMC = DR_OUT + '/results/lastlayer_pilot/lastlayer_nmc.csv'
N_MATCH = 795
N_DRAW_N = 5
SEED = 20261014
AMT = ['k20', 'N', 'half']
ACODE = {'k20': 0, 'N': 1, 'half': 2}
G = dict(B=2000, synthetic=False, out=OUT)


# ------------------------------------------------------------------ lesion categories (nmc order)
def lesion_cats(target, rel):
    """-> int array (len rel), -1 where no lesion annotation. Categories = NMCA.CATS order."""
    out = np.full(len(rel), -1)
    if target == 'RLDR':
        rows = {r['image_id']: r for r in csv.DictReader(open(os.path.join(PUB.per_image_lesion, 'task2', 'features.csv')))}
        for i, p in enumerate(rel):
            r = rows.get(os.path.splitext(os.path.basename(p))[0])
            if r is None:
                continue
            pres = lambda k: r[f'gt0_{k}_pres'] in ('1', 'True', '1.0')  # noqa: E731
            codes = {c for k, c in (('HE', 1), ('MA', 2), ('EX', 3), ('CWS', 4)) if pres(k)}
            if any(pres(k) for k in ('NV', 'FP', 'PRH', 'VH')):
                codes.add(5)
            out[i] = NMCA.category(codes)
    elif target == 'DDR':
        rows = {r['gdr_path']: r for r in PUB.read_csv(PUB.DDR_FEATURES)
                if r['gdr_cls'] in ('identical', 'same_photo_altered') and r['gdr_group_conflict'] == 'False'
                and r['gdr_use'] == 'main'}
        for i, p in enumerate(rel):
            r = rows.get(p)
            if r is None:
                continue
            codes = {c for k, c in (('HE', 1), ('MA', 2), ('EX', 3), ('SE', 4)) if r[f'{k}_pres'] in ('1', 'True', '1.0')}
            out[i] = NMCA.category(codes)
    return out


# ------------------------------------------------------------------ N draws
def n_draw_public(y, cal_idx, rng):
    if len(cal_idx) <= N_MATCH:
        return np.sort(cal_idx), True
    g = y[cal_idx]
    share = np.bincount(g, minlength=5) / len(g) * N_MATCH
    n_g = np.floor(share).astype(int)
    rest = N_MATCH - n_g.sum()
    n_g[np.argsort(-(share - n_g), kind='mergesort')[:rest]] += 1
    pick = []
    for c in range(5):
        pool = cal_idx[g == c]
        pick += list(rng.choice(pool, min(n_g[c], len(pool)), replace=False))
    return np.sort(np.array(pick)), False


def n_draw_nmc(y, pats, cal_pos, rng):
    pp = pats[cal_pos]
    pmax, nimg = {}, {}
    for p, s in zip(pp, y[cal_pos]):
        pmax[p] = max(pmax.get(p, -1), s)
        nimg[p] = nimg.get(p, 0) + 1
    chosen = []
    for s in (0, 1, 2):
        members = sorted(p for p in pmax if pmax[p] == s)
        target = N_MATCH * sum(nimg[p] for p in members) / len(cal_pos)
        cur = 0
        for j in rng.permutation(len(members)):
            p = members[j]
            if abs(cur + nimg[p] - target) < abs(cur - target):
                chosen.append(p)
                cur += nimg[p]
    sel = np.isin(pp, chosen)
    return cal_pos[sel], len(chosen)


# ------------------------------------------------------------------ public job
_CFG = None


def jd_of(job):
    global _CFG
    if _CFG is None:
        _CFG = PUB.load_config(CFG)
    for jd in PUB.expand(_CFG):
        if tuple(jd['job']) == tuple(job):
            return _CFG, jd
    raise KeyError(job)


def public_job(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    s, bb, hd, src, t = meta['job']
    y = z['y'].astype(int)
    pos = y >= 2
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(path.encode()))
        X = rng.normal(0, 1, (len(y), 32))
        X[:, 0] += y
        E = np.clip(y + rng.normal(0, 1, len(y)), 0, 4)
        P2 = 1 / (1 + np.exp(-(E - 1.6) * 2))
        pred0 = np.clip(np.rint(E), 0, 4)
        pm2 = lambda rep, li: pred0  # noqa: E731
        rel = np.array([str(p) for p in z['images']])
    else:
        cfg, jd = jd_of(meta['job'])
        d, _ = PUB.load(cfg, jd)
        keep = d['keep']
        X = np.asarray(d['X'], np.float64)[keep]
        assert np.array_equal(np.asarray(d['y'])[keep], y), 'label order differs from per_image'
        rel = np.asarray(d['rel'])[keep]
        E = z['score_E'].astype(np.float64)
        P2 = PUB.p2(z['probs_pre'])
        pred0 = z['pred_M0'][0]
        pm2 = lambda rep, li: z['pred_M2'][rep, li]  # noqa: E731
    groups = LLP.ddr_groups(PUB.ddr_set('DDR')[0]) if t == 'DDR' else np.arange(len(y))
    cats = lesion_cats(t, rel) if t in ('RLDR', 'DDR') else None
    W = PUB.img_weights(meta)[:G['B'] + 1]
    code, di = meta['set_code'], meta['dom_idx']
    ls = PUB.lsets_of(meta)
    res, crec, nrec = {}, [], []
    cache = {}
    for amt in AMT:
        if amt == 'N':
            units = []
            for rep in range(meta['n_split']):
                cal_all = np.nonzero(z['cal_mask'][rep])[0]
                for dr in range(N_DRAW_N):
                    cal, short = n_draw_public(y, cal_all, np.random.default_rng([SEED, 1, code, di, rep, dr]))
                    units.append((rep, None, dr, cal))
                    nrec.append(dict(split=rep, draw=dr, n_images=len(cal), short=short))
            rng = np.random.default_rng([SEED, 5, code, di])
            counts = np.vstack([np.ones((1, len(units))),
                                rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=G['B'])]).astype(float)
        else:
            ul = PUB.units(meta, amt)
            units = [(rep, li, ls[li][1], PUB.labelled_items(z, meta, rep, li)) for rep, li in ul]
            counts = PUB.unit_counts(len(ul), code, di, amt)[:G['B'] + 1]
        acc, lp = {}, {}
        U = len(units)
        for ui, (rep, li, dr, cal) in enumerate(units):
            ev = z['eval_mask'][rep]
            We = W[:, ev]
            if rep not in cache:
                cache[rep] = dict(locked=LLP.eval_rows(We, E[ev], pos[ev], pred0[ev] >= 2),
                                  t0s=LLP.eval_rows(We, P2[ev], pos[ev], None))
            cc = cache[rep]
            if amt == 'N':
                tb = PUB.FC.estimate_boundaries_midpoint(E[cal], y[cal])
                m2ref = E[ev] >= tb[1]
            else:
                m2ref = pm2(rep, li)[ev] >= 2
            m2 = LLP.eval_rows(We, None, pos[ev], m2ref)
            t0 = LLP.eval_rows(We, None, pos[ev], P2[ev] >= DIAG.t0_thr(P2[cal], pos[cal]))
            LLP.put(acc, ('locked', 'E[y]'), cc['locked'], ui, U)
            LLP.put(acc, ('M2', 'E[y]'), m2, ui, U)
            LLP.put(acc, ('T0', 'P2'), {**cc['t0s'], **t0}, ui, U)
            folds, nf = LLP.folds_patients([SEED, 3, code, di, rep, ACODE[amt], dr], y[cal], groups[cal])
            tu = LLP.train_unit('lr', X[cal], y[cal], np.ones(len(cal)), folds, nf)
            if tu is None:
                crec.append(dict(amount=amt, C='', nf=nf, nonconv='', n_train=len(cal)))
                LLP.put(acc, ('retrained', 'lr'), None, ui, U, keys=('auc', 'spec85', 'pass', 'sens', 'spec', 'rbacc', 'success'))
                continue
            scorer, thr, C, nfail = tu
            sev = scorer(X[ev])
            rr = LLP.eval_rows(We, sev, pos[ev], sev >= thr)
            LLP.put(acc, ('retrained', 'lr'), rr, ui, U)
            for k in ('auc', 'spec85', 'rbacc', 'sens', 'spec'):
                LLP.put(acc, ('d_vs_locked', 'lr'), {k: rr[k] - cc['locked'][k]}, ui, U)
            LLP.put(acc, ('d_vs_M2', 'lr'), {'rbacc': rr['rbacc'] - m2['rbacc']}, ui, U)
            LLP.put(acc, ('d_vs_T0', 'lr'), {'rbacc': rr['rbacc'] - t0['rbacc']}, ui, U)
            crec.append(dict(amount=amt, C=C, nf=nf, nonconv=nfail, n_train=len(cal)))
            if cats is not None and amt in ('N', 'half'):
                ce = cats[ev]
                for name, scv in (('retrained_specmatched', sev), ('locked_specmatched', E[ev])):
                    R_ = LLP.cat_rates(We, ce, LLP.specmatched_refer(scv, pos[ev], We))
                    for c, cname in enumerate(NMCA.CATS):
                        lp.setdefault((name, cname), np.full((We.shape[0], U), np.nan))[:, ui] = R_[:, c]
        for (meth, head), dct in acc.items():
            for k, M in dct.items():
                res[('all', amt, meth, head, k)] = LLP.reduce(M, counts)
        for (name, cname), M in lp.items():
            res[('lesion', amt, name, 'lr', cname)] = LLP.reduce(M, counts)
    lcnt = {NMCA.CATS[c]: int((cats == c).sum()) for c in range(len(NMCA.CATS))} if cats is not None else {}
    mm = dict(setting=s, backbone=bb, head=hd, source=src, target=t, fgadr=src == 'FGADR', set='-')
    return mm, res, crec, nrec, lcnt


# ------------------------------------------------------------------ NMC (matched N only)
def nmc_job(mi):
    m = NMCA.model_list()[mi]
    sd = G['setd']['main']
    data = G['data']
    ix = sd['idx']
    y, pats = sd['y'], sd['pats']
    pos = y >= 2
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(m['run'].encode()))
        X = rng.normal(0, 1, (len(ix), 32))
        X[:, 0] += y
        E = np.clip(y + rng.normal(0, 1, len(y)), 0, 4)
        P2 = 1 / (1 + np.exp(-(E - 1.5)))
        pred0 = np.minimum(np.clip(np.rint(E), 0, 4), 2)
    else:
        zf = np.load(os.path.join(LLP.backbones, m['run'], 'NMC.npz'))
        assert np.array_equal(zf['image_id'], data['image_id'])
        X = zf['feats'][ix].astype(np.float64)
        E_all, P2_all, pred0_all = NMCA.load_scores(m['run'], data)
        E, P2, pred0 = E_all[ix], P2_all[ix], pred0_all[ix]
    W2 = sd['W2']
    half = {u['split']: u for u in sd['units']['half']}
    units, nrec = [], []
    for k in range(NMCA.N_SPLIT):
        for dr in range(N_DRAW_N):
            cal, npat = n_draw_nmc(y, pats, half[k]['cal'], np.random.default_rng([SEED, 2, k, dr]))
            units.append((k, dr, cal, half[k]['ev']))
            nrec.append(dict(split=k, draw=dr, n_images=len(cal), n_patients=npat))
    R = np.random.default_rng([SEED, 6]).integers(0, len(units), (G['B'], len(units)))
    counts = LLP.S2A_counts(R, len(units))
    acc, crec, cache = {}, [], {}
    U = len(units)
    for ui, (k, dr, cal, ev) in enumerate(units):
        We = W2[:, ev]
        if k not in cache:
            cache[k] = dict(locked=LLP.eval_rows(We, E[ev], pos[ev], pred0[ev] >= 2),
                            t0s=LLP.eval_rows(We, P2[ev], pos[ev], None))
        cc = cache[k]
        thr = NMCA.m2_thr(E[cal], y[cal])
        m2 = LLP.eval_rows(We, None, pos[ev], (E[ev] >= thr[1]) if thr else np.zeros(ev.sum(), bool))
        if thr is None:
            m2 = {kk: np.full(We.shape[0], np.nan) for kk in m2}
        t0 = LLP.eval_rows(We, None, pos[ev], P2[ev] >= NMCA.t0_thr(P2[cal], y[cal]))
        LLP.put(acc, ('locked', 'E[y]'), cc['locked'], ui, U)
        LLP.put(acc, ('M2', 'E[y]'), m2, ui, U)
        LLP.put(acc, ('T0', 'P2'), {**cc['t0s'], **t0}, ui, U)
        cnt = {}
        for p in pats[cal]:
            cnt[p] = cnt.get(p, 0) + 1
        w = np.array([1.0 / cnt[p] for p in pats[cal]])
        folds, nf = LLP.folds_patients([SEED, 4, k, dr], y[cal], pats[cal])
        tu = LLP.train_unit('lr', X[cal], y[cal], w, folds, nf)
        if tu is None:
            crec.append(dict(amount='N', C='', nf=nf, nonconv='', n_train=len(cal)))
            LLP.put(acc, ('retrained', 'lr'), None, ui, U, keys=('auc', 'spec85', 'pass', 'sens', 'spec', 'rbacc', 'success'))
            continue
        scorer, t, C, nfail = tu
        sev = scorer(X[ev])
        rr = LLP.eval_rows(We, sev, pos[ev], sev >= t)
        LLP.put(acc, ('retrained', 'lr'), rr, ui, U)
        for kk in ('auc', 'spec85', 'rbacc', 'sens', 'spec'):
            LLP.put(acc, ('d_vs_locked', 'lr'), {kk: rr[kk] - cc['locked'][kk]}, ui, U)
        LLP.put(acc, ('d_vs_M2', 'lr'), {'rbacc': rr['rbacc'] - m2['rbacc']}, ui, U)
        LLP.put(acc, ('d_vs_T0', 'lr'), {'rbacc': rr['rbacc'] - t0['rbacc']}, ui, U)
        crec.append(dict(amount='N', C=C, nf=nf, nonconv=nfail, n_train=len(cal)))
    res = {('all', 'N', meth, head, kk): LLP.reduce(M, counts) for (meth, head), dct in acc.items() for kk, M in dct.items()}
    mm = dict(setting=m['setting'], backbone=m['backbone'], head=m['head'], source=m['source'], target='NMC',
              fgadr=m['fgadr'], set='main')
    return mm, res, crec, nrec, {}


def run_any(job):
    return nmc_job(job[1]) if job[0] == 'nmc' else public_job(job[1])


# ------------------------------------------------------------------ output
def subsets(meta):
    if meta['setting'] == 'S1':
        return ['with FGADR-trained'] + ([] if meta['fgadr'] else ['without FGADR-trained'])
    return ['lodo mean' if meta['setting'] == 'S2' else 'all6']


def diag_groups():
    out = {}
    for r in csv.DictReader(open(DIAG_SITE)):
        if r['level'] == 'group' and r['score'] == 'E' and r['metric'] == 'spec_at_sens85' and r['set'] in ('-', 'main'):
            out[(r['model_type'], r['backbone'], r['head'], r['train_site_or_heldout'], r['target'])] = (
                r['category'], r['boundary'] == 'True')
    return out


def verdict(meth, metric, lo, hi):
    if meth == 'd_vs_locked' and metric == 'spec85':
        return 'ordering improved' if lo > 0 else ('ordering worse' if hi < 0 else 'no difference')
    if meth == 'retrained' and metric == 'spec85':
        return 'target reachable' if lo >= 0.825 else 'target not reachable'
    return ''


def tidy(results, kind, cat22):
    rows, grp = [], {}
    for i, (meta, res, *_rest) in enumerate(results):
        for key, (pt, reps) in res.items():
            if key[0] != kind:
                continue
            lo, hi = LLP.ci(reps)
            rows.append(dict(model_type=meta['setting'], backbone=meta['backbone'], head=meta['head'],
                             train_site_or_heldout=meta['source'], target=meta['target'], set=meta['set'],
                             label_amount=key[1], method=key[2], refit_head=key[3], metric=key[4], estimate=pt, lo=lo, hi=hi,
                             ci_type='split_inclusive_patient' if meta['target'] == 'NMC' else 'split_inclusive',
                             level='model', n_models=1, fgadr_flag=meta['fgadr'], verdict=verdict(key[2], key[4], lo, hi),
                             source_exp='lastlayer'))
        for g in subsets(meta):
            grp.setdefault((meta['setting'], meta['backbone'], meta['head'], g, meta['target'], meta['set']), []).append(i)
    for g, ids in grp.items():
        keys = set.intersection(*[{k for k in results[i][1] if k[0] == kind} for i in ids])
        cat, bnd = cat22.get(g[:5], ('', False))
        for key in sorted(keys, key=str):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                pt = float(np.nanmean([results[i][1][key][0] for i in ids]))
                reps = np.nanmean(np.stack([results[i][1][key][1] for i in ids]), 0)
            lo, hi = LLP.ci(reps)
            rows.append(dict(model_type=g[0], backbone=g[1], head=g[2], train_site_or_heldout=g[3], target=g[4], set=g[5],
                             label_amount=key[1], method=key[2], refit_head=key[3], metric=key[4], estimate=pt, lo=lo, hi=hi,
                             ci_type='split_inclusive_patient' if g[4] == 'NMC' else 'split_inclusive', level='group',
                             n_models=len(ids), fgadr_flag=g[3], verdict=verdict(key[2], key[4], lo, hi), source_exp='lastlayer',
                             diag_category=cat, diag_boundary=bnd))
    return rows


def lastlayer_pilot_rows(cat22):
    rows = []
    for r in csv.DictReader(open(LASTLAYER_PILOT_NMC)):
        if r['set'] != 'main' or r['label_amount'] not in ('k20', 'half') or r['refit_head'] == 'ord':
            continue
        r = dict(r)
        if r['train_site_or_heldout'] == 'lodo mean of 6':
            r['train_site_or_heldout'] = 'lodo mean'
        r['source_exp'] = 'lastlayer_pilot'
        if r['level'] == 'group':
            cat, bnd = cat22.get((r['model_type'], r['backbone'], r['head'], r['train_site_or_heldout'], 'NMC'), ('', False))
            r.update(diag_category=cat, diag_boundary=bnd)
        rows.append(r)
    return rows


def interpretations(rows):
    out = {}
    for r in rows:
        if r['level'] != 'group' or r['metric'] != 'spec85' or r['method'] not in ('d_vs_locked', 'retrained'):
            continue
        k = (r['model_type'], r['backbone'], r['head'], r['train_site_or_heldout'], r['target'], r['label_amount'])
        out.setdefault(k, {})[r['method']] = r['verdict']
    summ = []
    for k, v in out.items():
        j1, j2 = v.get('d_vs_locked') == 'ordering improved', v.get('retrained') == 'target reachable'
        summ.append(dict(zip(('model_type', 'backbone', 'head', 'train_site_or_heldout', 'target', 'label_amount'), k),
                         judgement1=v.get('d_vs_locked'), judgement2=v.get('retrained'),
                         interpretation='1 and 2 met: fixable within the features' if j1 and j2 else
                         ('only 1 met: partial improvement' if j1 else '1 not met: not fixable by the last layer')))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--procs', type=int, default=40)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--nboot', type=int, default=2000)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert NMC.sha(PREREG) == PREREG_SHA, 'pre-registration changed'
    if a.stage == 'synthetic':
        assert not a.out.startswith(OUT)
        G.update(synthetic=True, B=a.nboot, out=a.out)
        for mod in (NMCA, DIAG, LLP):
            mod.G.update(synthetic=True, B=a.nboot)
    else:
        assert a.out == OUT and a.nboot == 2000 and a.limit == 0
        p = os.path.join(OUT, 'run', 'ran.json')
        os.makedirs(os.path.dirname(p), exist_ok=True)
        assert not os.path.exists(p), f'{p} exists: already ran once'
        json.dump(dict(start=NMC.now(), prereg_sha256=PREREG_SHA, argv=sys.argv), open(p, 'w'))
    os.makedirs(G['out'], exist_ok=True)
    t0 = NMC.now()
    data = NMCA.load_data()
    NMCA.G['data'] = data
    G['data'] = data
    G['setd'] = {'main': NMCA.build_set('main', data)}
    pub = DIAG.public_paths()
    if a.limit:
        pub = pub[:a.limit]
    nm = list(range(57)) if not a.limit else [14, 20]
    # longest first: DDR jobs, then the rest
    pub = sorted(pub, key=lambda p: (not p.endswith('__DDR.npz'), p))
    jobs = [('pub', p) for p in pub] + [('nmc', mi) for mi in nm]
    with Pool(a.procs) as pool:
        results = pool.map(run_any, jobs, chunksize=1)
    cat22 = diag_groups()
    rows = tidy(results, 'all', cat22) + lastlayer_pilot_rows(cat22)
    NMC.write_csv(os.path.join(G['out'], 'lastlayer_all_sites.csv'), rows)
    NMC.write_csv(os.path.join(G['out'], 'verdict_summary.csv'), interpretations(rows))
    lrows = tidy(results, 'lesion', cat22)
    lc = {(m['setting'], m['backbone'], m['head'], m['source'], m['target']): c for m, _, _, _, c in results if c}
    for r in lrows:
        if r['level'] == 'model':
            r['category_images'] = lc.get((r['model_type'], r['backbone'], r['head'], r['train_site_or_heldout'], r['target']), {}).get(r['metric'], '')
    NMC.write_csv(os.path.join(G['out'], 'lastlayer_lesion_profile_public.csv'), lrows)
    NMC.write_csv(os.path.join(G['out'], 'c_choice.csv'),
                  [dict(model_type=m['setting'], backbone=m['backbone'], head=m['head'], source=m['source'], target=m['target'], **r)
                   for m, _, cr, _, _ in results for r in cr])
    NMC.write_csv(os.path.join(G['out'], 'n_draws.csv'),
                  [dict(model_type=m['setting'], backbone=m['backbone'], head=m['head'], source=m['source'], target=m['target'], **r)
                   for m, _, _, nr, _ in results for r in nr])
    info = dict(start=t0, end=NMC.now(), prereg_sha256=PREREG_SHA, script_sha256=NMC.sha(os.path.abspath(__file__)),
                n_jobs=len(jobs), B=G['B'], N=N_MATCH, synthetic=G['synthetic'])
    json.dump(info, open(os.path.join(G['out'], 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
