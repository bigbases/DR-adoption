"""deploy_lesion tasks 1, 2, 4 (adopting-institution view) from the saved per_image_lesion per-image files. CPU only, no inference.

Stages (each runs once; lock file <stage folder>/ran.json; pre-registration sha256 asserted):
  refit  CE jobs: recompute the recal_benchmark M5 / M5b head fits (same functions, same inputs, torch threads 1),
         assert the evaluation probabilities are bit-identical to the stored per_image_lesion prob_M5 / prob_M5b,
         and cache P(>=2) of the labelled images (needed for thresholds T5 / T5b).
  task1  labels needed for referral sens > 0.85 and spec > 0.825 (success rate, threshold method T0/T5/T5b)
  task2  decision curves (net benefit), reference = P0 (uncalibrated P(>=2) >= pt)
  task4  order quality before / after head retraining (Spearman, AUC), oracle order / boundary shares

--synthetic: builds random per-image files with the unchanged per_image_lesion run_job (random features/heads) in the
scratch folder given by --out and runs every stage there; used only to test the code, results discarded.

Usage:
  E="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
  $E python analysis/rq1_deploy_rules.py refit --procs 36
  $E python analysis/rq1_deploy_rules.py task1 --procs 36   (then task2, task4)
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import json
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np

import lib_deploy as C  # noqa: E402

R, B = C.R, C.B
FC, FCE, PDB, WT = R.FC, R.FCE, R.PDB, R.WT
K = C.K
SENS_T, SPEC_T, SUCC_T = 0.85, 0.825, 0.8
PTS = np.round(np.arange(1, 51) / 100, 2)
MAIN = (PTS >= 0.05 - 1e-9) & (PTS <= 0.30 + 1e-9)
REP_PTS = [0.05, 0.10, 0.20]
REP_IDX = [int(np.argmin(np.abs(PTS - p))) for p in REP_PTS]
LF = ['M0', 'M1', 'M1q']

G = dict(cfg=None, cfg_path=None, per_image=None, out=None, synthetic=False)


def p2(P):
    """P(grade >= 2) from float32 class probabilities (summed in float64)."""
    return P[..., 2:].astype(np.float64).sum(-1)


def job_files():
    cfg, jobs = C.jobs_from_config(G['cfg_path'])
    out = []
    for jd in jobs:
        p = os.path.join(G['per_image'], C.jkey(jd['job']) + '.npz')
        if os.path.exists(p):
            out.append((jd, p))
    return cfg, out


def cache_path(job):
    return os.path.join(G['out'], 'cache', C.jkey(job) + '.npz')


# ------------------------------------------------------------------ refit (M5 / M5b labelled-image P>=2)
def _get_head(jd):
    if G['synthetic']:
        return _synthetic_data(jd)
    R.CFG = G['cfg']
    return R.prepare(R.load(jd))


def refit_job(jd_path):
    import torch
    torch.set_num_threads(B.TORCH_THREADS)
    jd, path = jd_path
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    if meta['head'] != 'ce':
        return None
    d = _get_head(jd)
    assert np.array_equal(d['y'], z['y'].astype(int)), 'label order differs from per_image_lesion file'
    X, y = d['X'], d['y']
    ls = C.lsets(meta)
    ncal = z['idx_cal'].shape[1]
    lab = {m: np.full((z['idx_cal'].shape[0], len(ls), ncal), np.nan) for m in R.PROB}
    fits = dict(M5=FCE.optimize_full_head, M5b=WT.fit_full_ce_w)
    for rep in range(z['idx_cal'].shape[0]):
        ev = z['idx_eval'][rep]
        for li, (lb, dr) in enumerate(ls):
            item = C.labelled_items(z, rep, lb, dr)
            for m, fit in fits.items():
                Wf, bf = fit(d['W'], d['b'], X[item], y[item])
                pe = B.softmax((X[ev] @ Wf.T + bf).astype(np.float64)).astype(np.float32)
                if not np.array_equal(pe, z[f'prob_{m}'][rep, li]):
                    diff = float(np.abs(pe - z[f'prob_{m}'][rep, li]).max())
                    raise RuntimeError(f'STOP refit mismatch {jd["job"]} rep {rep} {lb}:{dr} {m} max|diff|={diff}')
                pl = B.softmax((X[item] @ Wf.T + bf).astype(np.float64)).astype(np.float32)
                lab[m][rep, li, :len(item)] = p2(pl)
    os.makedirs(os.path.dirname(cache_path(jd['job'])), exist_ok=True)
    np.savez_compressed(cache_path(jd['job']), lab_P2_M5=lab['M5'], lab_P2_M5b=lab['M5b'], meta=z['meta'],
                        source_sha256=C.sha(path))
    return dict(job=list(jd['job']), bit_identical=True, cache=cache_path(jd['job']))


def stage_refit(procs):
    folder = os.path.join(G['out'], 'cache')
    C.take_lock(folder, synthetic=G['synthetic'])
    t0 = C.now()
    _, jf = job_files()
    with Pool(procs) as pool:
        res = [r for r in pool.imap_unordered(refit_job, jf) if r]
    json.dump(dict(start=t0, end=C.now(), n_jobs=len(res), all_bit_identical=all(r['bit_identical'] for r in res),
                   jobs=sorted(res, key=lambda r: r['job'])), open(os.path.join(folder, 'refit_manifest.json'), 'w'),
              indent=1)
    print('refit', len(res), 'jobs bit-identical')


# ------------------------------------------------------------------ decisions shared by tasks 1 and 2
def t_threshold(scores_lab, pos_lab):
    sp = np.sort(scores_lab[pos_lab])[::-1]
    npos = len(sp)
    if npos == 0:
        return -np.inf
    m = (85 * npos + 99) // 100          # ceil(0.85 n+) in integers
    return sp[m - 1]


def load_job(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    y = z['y'].astype(int)
    P0 = p2(z['probs_pre'])
    cache = None
    if meta['head'] == 'ce':
        cache = np.load(cache_path(tuple(meta['job'])))
    return z, meta, y, P0, cache


def decisions(z, meta, y, P0, cache, rep):
    """Fixed referral decisions on the evaluation half of split rep.
    -> list of (method, label, draw, ref bool (ne,)) and dict of per-li P5 scores."""
    ev = z['idx_eval'][rep]
    out = [(m, 'none', 0, z[f'pred_{m}'][rep] >= 2) for m in meta['methods_labelfree']]
    ls = C.lsets(meta)
    for li, (lb, dr) in enumerate(ls):
        for m in meta['methods_labelled']:
            out.append((m, lb, dr, z[f'pred_{m}'][rep, li] >= 2))
        item = C.labelled_items(z, rep, lb, dr)
        pos = y[item] >= 2
        out.append(('T0', lb, dr, P0[ev] >= t_threshold(P0[item], pos)))
        if cache is not None:
            for m in ('M5', 'M5b'):
                sl = cache[f'lab_P2_{m}'][rep, li, :len(item)]
                assert np.isfinite(sl).all()
                out.append(('T' + m[1:], lb, dr, p2(z[f'prob_{m}'][rep, li]) >= t_threshold(sl, pos)))
    return out


# ------------------------------------------------------------------ task 1
def task1_job(path):
    z, meta, y, P0, cache = load_job(path)
    Wb = C.boot_weights(meta)
    acc = {}
    for rep in range(z['idx_eval'].shape[0]):
        ev = z['idx_eval'][rep]
        pos = y[ev] >= 2
        We = Wb[:, ev]
        dec = decisions(z, meta, y, P0, cache, rep)
        A = np.hstack([np.column_stack([pos & r, ~pos & ~r]) for *_, r in dec]).astype(float)
        cnt = (We @ A).reshape(len(We), len(dec), 2)
        with np.errstate(invalid='ignore', divide='ignore'):
            sens = cnt[:, :, 0] / (We @ pos.astype(float))[:, None]
            spec = cnt[:, :, 1] / (We @ (~pos).astype(float))[:, None]
        for i, (m, lb, dr, _) in enumerate(dec):
            a = acc.setdefault((m, lb), dict(sens=[], spec=[]))
            a['sens'].append(sens[:, i])
            a['spec'].append(spec[:, i])
    rows, reps = [], {}
    for (m, lb), a in acc.items():
        s, p = np.array(a['sens']), np.array(a['spec'])       # (units, B+1)
        succ = (s[:, 0] > SENS_T) & (p[:, 0] > SPEC_T)
        sm, pm = s.mean(0), p.mean(0)
        reps[(m, lb)] = np.stack([sm, pm])
        rows.append(dict(method=m, label=lb, n_units=len(s), success_rate=succ.mean(),
                         sens_only_rate=(s[:, 0] > SENS_T).mean(), sens_mean=sm[0], sens_lo=C.pct(sm[1:])[0],
                         sens_hi=C.pct(sm[1:])[1], spec_mean=pm[0], spec_lo=C.pct(pm[1:])[0], spec_hi=C.pct(pm[1:])[1]))
    return meta, rows, reps


def required(rate_by_label, labelfree):
    if labelfree:
        return '0' if rate_by_label['none'] >= SUCC_T else 'not reached'
    for lb in C.LABELS:
        if lb in rate_by_label and rate_by_label[lb] >= SUCC_T:
            return lb
    return 'not reached'


def _cells(results):
    cells = {}
    for meta, rows, reps in results:
        cells.setdefault(C.cell_of(meta['job']), []).append((meta, rows, reps))
    return cells


def _subsets(items):
    return [('with FGADR', items), ('without FGADR', [it for it in items if it[0]['job'][4] != 'FGADR'])]


def stage_task1(procs):
    folder = os.path.join(G['out'], 'task1')
    C.take_lock(folder, synthetic=G['synthetic'])
    t0 = C.now()
    _, jf = job_files()
    with Pool(procs) as pool:
        results = pool.map(task1_job, [p for _, p in jf])
    per, req = [], []
    for meta, rows, reps in results:
        jb = dict(zip(['setting', 'backbone', 'head', 'source', 'target'], meta['job']))
        for r in rows:
            per.append({**jb, **r})
        for m in sorted({r['method'] for r in rows}):
            rb = {r['label']: r['success_rate'] for r in rows if r['method'] == m}
            req.append({**jb, 'method': m, 'required_label': required(rb, m in LF),
                        **{f'rate_{lb}': rb.get(lb, np.nan) for lb in ['none'] + C.LABELS}})
    C.write_csv(os.path.join(folder, 'per_target.csv'), per)
    C.write_csv(os.path.join(folder, 'required_labels_per_target.csv'), req)
    cell_rows, cnt_rows = [], []
    for cell, items in sorted(_cells(results).items()):
        for sub, its in _subsets(items):
            keys = sorted({(r['method'], r['label']) for _, rows, _ in its for r in rows})
            for m, lb in keys:
                rr = [next(r for r in rows if r['method'] == m and r['label'] == lb) for _, rows, _ in its]
                rp = np.mean([reps[(m, lb)] for *_, reps in its], 0)
                cell_rows.append(dict(setting=cell[0], backbone=cell[1], head=cell[2], subset=sub, method=m, label=lb,
                                      n_targets=len(its), success_rate_mean=np.mean([r['success_rate'] for r in rr]),
                                      sens_only_rate_mean=np.mean([r['sens_only_rate'] for r in rr]),
                                      sens_mean=rp[0, 0], sens_lo=C.pct(rp[0, 1:])[0], sens_hi=C.pct(rp[0, 1:])[1],
                                      spec_mean=rp[1, 0], spec_lo=C.pct(rp[1, 1:])[0], spec_hi=C.pct(rp[1, 1:])[1]))
            tg = {(meta['job'][3], meta['job'][4]) for meta, *_ in its}
            for m in sorted({r['method'] for r in req}):
                rq = [r['required_label'] for r in req if (r['setting'], r['backbone'], r['head']) == cell
                      and r['method'] == m and (r['source'], r['target']) in tg]
                if rq:
                    cnt_rows.append(dict(setting=cell[0], backbone=cell[1], head=cell[2], subset=sub, method=m,
                                         n_targets=len(rq), **{f'n_{k}': rq.count(k) for k in
                                                               ['0'] + C.LABELS + ['not reached']}))
    C.write_csv(os.path.join(folder, 'per_cell.csv'), cell_rows)
    C.write_csv(os.path.join(folder, 'required_labels_per_cell.csv'), cnt_rows)
    json.dump(dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, n_jobs=len(results), config=G['cfg_path'],
                   per_image=G['per_image'], n_boot=C.N_BOOT), open(os.path.join(folder, 'manifest.json'), 'w'), indent=1)
    print('task1 done', len(results))


# ------------------------------------------------------------------ task 2
def task2_job(path):
    z, meta, y, P0, cache = load_job(path)
    Wb = C.boot_weights(meta)
    wr = PTS / (1 - PTS)
    curves, reps = {}, {}

    def add(key, tp_pt, fp_pt, n_pt, tpw, fpw, nw):
        """tp_pt/fp_pt: point counts (50,), tpw/fpw: weighted counts (B+1, 3) at REP_PTS."""
        curves.setdefault(key, []).append(tp_pt / n_pt - fp_pt / n_pt * wr)
        reps.setdefault(key, []).append(tpw / nw[:, None] - fpw / nw[:, None] * wr[REP_IDX])

    for rep in range(z['idx_eval'].shape[0]):
        ev = z['idx_eval'][rep]
        pos = y[ev] >= 2
        We = Wb[:, ev]
        n = float(len(ev))
        nw = We.sum(1)
        posf, negf = pos.astype(float), (~pos).astype(float)
        # treat all
        tpw, fpw = We @ posf, We @ negf
        add(('all', 'none'), np.full(50, posf.sum()), np.full(50, negf.sum()), n,
            np.repeat(tpw[:, None], 3, 1), np.repeat(fpw[:, None], 3, 1), nw)
        # threshold strategies P0 (per split), P5 / P5b (per split x label set)
        sc = [(('P0', 'none'), P0[ev])]
        if cache is not None:
            for li, (lb, dr) in enumerate(C.lsets(meta)):
                for m in ('M5', 'M5b'):
                    sc.append((('P' + m[1:], lb), p2(z[f'prob_{m}'][rep, li])))
        for key, s in sc:
            ref = s[:, None] >= PTS[None, :]                           # (ne, 50)
            tp, fp = (ref & pos[:, None]).sum(0), (ref & ~pos[:, None]).sum(0)
            rr = ref[:, REP_IDX]
            A = np.hstack([rr & pos[:, None], rr & ~pos[:, None]]).astype(float)
            cw = We @ A
            add(key, tp, fp, n, cw[:, :3], cw[:, 3:], nw)
        # fixed decisions
        dec = decisions(z, meta, y, P0, cache, rep)
        A = np.hstack([np.column_stack([pos & r, ~pos & r]) for *_, r in dec]).astype(float)
        cw = (We @ A).reshape(len(We), len(dec), 2)
        for i, (m, lb, dr, r) in enumerate(dec):
            add((m, lb), np.full(50, float((pos & r).sum())), np.full(50, float((~pos & r).sum())), n,
                np.repeat(cw[:, i, :1], 3, 1), np.repeat(cw[:, i, 1:], 3, 1), nw)
    cur = {k: np.mean(v, 0) for k, v in curves.items()}
    rp = {k: np.mean(v, 0) for k, v in reps.items()}           # (B+1, 3)
    cur[('none', 'none')] = np.zeros(50)
    rp[('none', 'none')] = np.zeros((C.N_BOOT + 1, 3))
    return meta, cur, rp


def _nb_rows(cur, rp):
    ref_c, ref_r = cur[('P0', 'none')], rp[('P0', 'none')]
    rows = []
    for (s, lb) in sorted(cur):
        r = dict(strategy=s, label=lb, frac_pts_above_P0=float(np.mean(cur[(s, lb)][MAIN] > ref_c[MAIN])))
        for j, p in enumerate(REP_PTS):
            d = rp[(s, lb)][:, j] - ref_r[:, j]
            lo, hi = C.pct(d[1:])
            nlo, nhi = C.pct(rp[(s, lb)][1:, j])
            r.update({f'nb_{p}': rp[(s, lb)][0, j], f'nb_{p}_lo': nlo, f'nb_{p}_hi': nhi,
                      f'diff_P0_{p}': d[0], f'diff_P0_{p}_lo': lo, f'diff_P0_{p}_hi': hi,
                      f'verdict_{p}': ('net benefit differs (+)' if lo > 0 else 'net benefit differs (-)' if hi < 0 else 'difference unclear')
                      if s != 'P0' else ''})
        rows.append(r)
    return rows


def stage_task2(procs):
    folder = os.path.join(G['out'], 'task2')
    C.take_lock(folder, synthetic=G['synthetic'])
    t0 = C.now()
    _, jf = job_files()
    with Pool(procs) as pool:
        results = pool.map(task2_job, [p for _, p in jf])
    per, curve_rows = [], []
    for meta, cur, rp in results:
        jb = dict(zip(['setting', 'backbone', 'head', 'source', 'target'], meta['job']))
        per += [{**jb, **r} for r in _nb_rows(cur, rp)]
        for (s, lb), v in sorted(cur.items()):
            curve_rows.append({**jb, 'strategy': s, 'label': lb, **{f'pt_{p:.2f}': x for p, x in zip(PTS, v)}})
    C.write_csv(os.path.join(folder, 'per_target.csv'), per)
    C.write_csv(os.path.join(folder, 'curves_per_target.csv'), curve_rows)
    cell_rows, cell_curves = [], []
    for cell, items in sorted(_cells(results).items()):
        for sub, its in _subsets(items):
            keys = set.intersection(*[set(c) for _, c, _ in its])
            cur = {k: np.mean([c[k] for _, c, _ in its], 0) for k in keys}
            rp = {k: np.mean([r[k] for *_, r in its], 0) for k in keys}
            cc = dict(setting=cell[0], backbone=cell[1], head=cell[2], subset=sub, n_targets=len(its))
            cell_rows += [{**cc, **r} for r in _nb_rows(cur, rp)]
            cell_curves += [{**cc, 'strategy': s, 'label': lb, **{f'pt_{p:.2f}': x for p, x in zip(PTS, v)}}
                            for (s, lb), v in sorted(cur.items())]
    C.write_csv(os.path.join(folder, 'per_cell.csv'), cell_rows)
    C.write_csv(os.path.join(folder, 'curves_per_cell.csv'), cell_curves)
    json.dump(dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, n_jobs=len(results), pts=PTS.tolist(),
                   main_range=[0.05, 0.30], rep_pts=REP_PTS), open(os.path.join(folder, 'manifest.json'), 'w'), indent=1)
    print('task2 done', len(results))


# ------------------------------------------------------------------ task 4
def _order(s, yv, We):
    rho = C.wspearman(s, yv, We)
    auc = np.column_stack([C.wauc(s, yv >= k, We) for k in range(1, K)])
    with np.errstate(invalid='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mauc = np.nanmean(auc, 1)
    return rho, auc, mauc


def _wbacc(yv, p, We):
    return C.bacc_from(We @ C.wbacc_counts(yv, p))


def task4_job(path):
    z, meta, y, P0, cache = load_job(path)
    if meta['head'] != 'ce':
        return None
    Wb = C.boot_weights(meta)
    E = z['score_E'].astype(np.float64)
    acc = {}
    ls = C.lsets(meta)
    for rep in range(z['idx_eval'].shape[0]):
        ev = z['idx_eval'][rep]
        yv, We = y[ev], Wb[:, ev]
        pre = E[ev]
        rho0, auc0, m0 = _order(pre, yv, We)
        or0 = _wbacc(yv, FC.predict_with_boundaries(pre, PDB.fit_c2(pre, yv)), We)
        for li, (lb, dr) in enumerate(ls):
            b3 = _wbacc(yv, z['pred_M3'][rep, li].astype(int), We)
            for m in ('M5', 'M5b'):
                post = z[f'E_{m}'][rep, li].astype(np.float64)
                rho1, auc1, m1 = _order(post, yv, We)
                or1 = _wbacc(yv, FC.predict_with_boundaries(post, PDB.fit_c2(post, yv)), We)
                bm = _wbacc(yv, z[f'pred_{m}'][rep, li].astype(int), We)
                order = or1 - or0
                v = dict(rho_pre=rho0, rho_post=rho1, rho_diff=rho1 - rho0, mauc_pre=m0, mauc_post=m1,
                         mauc_diff=m1 - m0, oracle_pre=or0, oracle_post=or1, order_share=order,
                         bacc_m=bm, bacc_M3=b3, bacc_diff_M3=bm - b3, boundary_share=(bm - b3) - order)
                for k in range(K - 1):
                    v[f'auc{k + 1}_pre'], v[f'auc{k + 1}_post'] = auc0[:, k], auc1[:, k]
                a = acc.setdefault((m, lb), {})
                for kk, x in v.items():
                    a.setdefault(kk, []).append(x)
    reps = {key: {kk: np.nanmean(np.array(x), 0) if kk.startswith('auc') else np.mean(np.array(x), 0)
                  for kk, x in a.items()} for key, a in acc.items()}
    return meta, reps


BOOT4 = ['rho_pre', 'rho_post', 'rho_diff', 'mauc_pre', 'mauc_post', 'mauc_diff', 'order_share']


def _t4_rows(reps):
    rows = []
    for (m, lb), v in sorted(reps.items()):
        r = dict(method=m, label=lb)
        for kk, x in v.items():
            r[kk] = x[0]
            if kk in BOOT4:
                r[kk + '_lo'], r[kk + '_hi'] = C.pct(x[1:])
        lo, hi = r['mauc_diff_lo'], r['mauc_diff_hi']
        r['verdict'] = 'retraining changes ordering (+)' if lo > 0 else 'retraining changes ordering (-)' if hi < 0 else 'difference unclear'
        if r['bacc_diff_M3'] < 0:
            neg = [n for n, x in (('ordering share', r['order_share']), ('boundary share', r['boundary_share'])) if x < 0]
            r['negative_share'] = '+'.join(neg) if neg else 'none'
        else:
            r['negative_share'] = ''
        rows.append(r)
    return rows


def stage_task4(procs):
    folder = os.path.join(G['out'], 'task4')
    C.take_lock(folder, synthetic=G['synthetic'])
    t0 = C.now()
    _, jf = job_files()
    with Pool(procs) as pool:
        results = [r for r in pool.map(task4_job, [p for _, p in jf]) if r]
    per = []
    for meta, reps in results:
        jb = dict(zip(['setting', 'backbone', 'head', 'source', 'target'], meta['job']))
        per += [{**jb, **r} for r in _t4_rows(reps)]
    C.write_csv(os.path.join(folder, 'per_target.csv'), per)
    cells = {}
    for meta, reps in results:
        cells.setdefault(C.cell_of(meta['job']), []).append((meta, reps))
    cell_rows = []
    for cell, items in sorted(cells.items()):
        for sub, its in _subsets(items):
            keys = sorted(its[0][1])
            reps = {k: {kk: np.mean([r[k][kk] for _, r in its], 0) for kk in its[0][1][k]} for k in keys}
            cell_rows += [dict(setting=cell[0], backbone=cell[1], head=cell[2], subset=sub, n_targets=len(its), **r)
                          for r in _t4_rows(reps)]
    C.write_csv(os.path.join(folder, 'per_cell.csv'), cell_rows)
    s3 = [r for r in per if r['setting'] == 'S3' and r['bacc_diff_M3'] < 0]
    C.write_csv(os.path.join(folder, 's3_negative_cases.csv'), s3 or [dict(note='none')])
    json.dump(dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, n_jobs=len(results)),
              open(os.path.join(folder, 'manifest.json'), 'w'), indent=1)
    print('task4 done', len(results))


# ------------------------------------------------------------------ synthetic test data
SYN_JOBS = [('S1', 'resnet50', 'ce', 'APTOS', 'RLDR'), ('S1', 'resnet50', 'coral', 'APTOS', 'RLDR'),
            ('S1', 'resnet50', 'ce', 'IDRID', 'FGADR'), ('S1', 'resnet50', 'coral', 'IDRID', 'FGADR'),
            ('S3', 'resnet50', 'ce', 'all6', 'RLDR')]


def _synthetic_data(jd):
    s, bb, hd, src, t = jd['job']
    rng = np.random.default_rng(zlib.crc32(C.jkey(jd['job']).encode()))
    n, f = 220, 16
    y = np.repeat(np.arange(K), [60, 40, 70, 30, 20])
    X = (rng.normal(size=(n, f)) + y[:, None] * 0.3).astype(np.float32)
    imgs = np.array([f'/synthetic/{t}/{i}.jpg' for i in range(n)])
    if hd == 'coral':
        w = rng.normal(size=f) * 0.3
        b = np.array([0.5, 0.0, -0.5, -1.0])
        lg = ((X.astype(np.float64) @ w)[:, None] + b).astype(np.float32)
        d = dict(y=y, X=X, logits=lg, head='coral', w=w, b=b, set='full', run='synthetic', images=imgs)
    else:
        W = (rng.normal(size=(K, f)) * 0.3).astype(np.float32)
        b = np.zeros(K, np.float32)
        d = dict(y=y, X=X, logits=(X @ W.T + b).astype(np.float32), head='ce', W=W, b=b,
                 set='crossval' if s == 'S3' else 'full', run='synthetic', images=imgs)
    return R.prepare(d)


def make_synthetic(procs):
    os.makedirs(G['per_image'], exist_ok=True)
    cfg = dict(domains=C.B.DOMS, models=[])
    R.CFG = cfg
    R.load = lambda jd: _synthetic_data(jd)
    for job in SYN_JOBS:
        R.run_job(dict(job=job, entry=0), out_dir=G['per_image'])
    G['cfg_path'] = os.path.join(G['out'], 'synthetic_config.json')
    json.dump(dict(domains=C.B.DOMS, models=[
        {'setting': 'S1', 'loader': 'single_source_npz', 'backbones': ['resnet50'], 'heads': ['ce', 'coral'],
         'sources': ['APTOS', 'IDRID'], 'targets': 'all_but_source', 'run': {}, 'head_ckpt': {}},
        {'setting': 'S3', 'loader': 'all6_crossval_npz', 'backbone': 'resnet50', 'head': 'ce', 'targets': ['RLDR'],
         'source': 'all6', 'run': '', 'path': ''}]), open(G['cfg_path'], 'w'))
    G['cfg'] = json.loads(open(G['cfg_path']).read().replace('$DR_OUT', DR_OUT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['refit', 'task1', 'task2', 'task4', 'synthetic_all'])
    ap.add_argument('--config', default=C.CFG_DEFAULT)
    ap.add_argument('--per_image', default=C.PER_IMAGE)
    ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    C.check_prereg()
    G.update(cfg_path=a.config, cfg=json.loads(open(a.config).read().replace('$DR_OUT', DR_OUT)), per_image=a.per_image, out=a.out)
    if a.stage == 'synthetic_all':
        assert not a.out.startswith(C.SSD), 'synthetic runs go to a scratch folder'
        G.update(synthetic=True, per_image=os.path.join(a.out, 'per_image'))
        make_synthetic(a.procs)
        for f in (stage_refit, stage_task1, stage_task2, stage_task4):
            f(a.procs)
        return
    assert a.out == C.OUT or not a.out.startswith(C.SSD)
    dict(refit=stage_refit, task1=stage_task1, task2=stage_task2, task4=stage_task4)[a.stage](a.procs)


if __name__ == '__main__':
    main()
