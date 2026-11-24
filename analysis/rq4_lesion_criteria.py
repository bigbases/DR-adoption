"""deploy_lesion task 3: lesion criteria of each judge (institution label = 45-expert consensus, EyePACS label,
models M0 / M2 / M3 / M4b / M5b) on Retinal-Lesions (= GDRBench RLDR). CPU only, reads saved files only.

Axis L: one stacked cumulative-logit fit (consensus + EyePACS rows, common thresholds, no source term) of
the 18 per_image_lesion gt0 features (6 types x presence / log(1+count) / log(1+per mille area), standardised over
1,593 images) with the unchanged per_image_lesion ord_fit; L = X beta. Auxiliary axis: raw log(1 + per mille HE area).
Per judge and split x draw: weighted cumulative logit grade ~ x on the evaluation half (Newton, grad < 1e-6),
boundary k-1|k at theta_{k-1}/beta; d_k = position(judge) - position(institution label);
D = sum |d_k| over boundaries estimable for both; dD(method) = D(M0) - D(method) over boundaries estimable
for institution, M0 and the method. Bootstrap: per_image_lesion weights, refit per replicate (start = point estimate),
estimable sets fixed from the point estimate, replicates with a non-converged / non-finite fit dropped.

Usage:
  E="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
  $E python analysis/rq4_lesion_criteria.py run --procs 36          # once
  $E python analysis/rq4_lesion_criteria.py synthetic --out <scratch>  # test only
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import csv
import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np

import lib_deploy as C  # noqa: E402

import rq4_lesion_weights as LF  # noqa: E402  (unchanged; its sha assert runs only in its __main__)

K = C.K
FEATURES = os.path.join(C.per_image_lesion, 'task2', 'features.csv')
GRADES = os.path.join(LF.RL, 'dr_grades.csv')
LABELS3 = ['k20', 'half']
METHODS = ['M2', 'M3', 'M4b', 'M5b']
AXES = ['L', 'area_HE']
TARGET = 'RLDR'
G = dict(per_image=C.PER_IMAGE, cfg_path=C.CFG_DEFAULT, out=C.OUT, features=FEATURES, grades=GRADES, synthetic=False)


def iid(p):
    return os.path.basename(str(p))[:-4]


def build_axes(folder):
    rows = list(csv.DictReader(open(G['features'])))
    gr = {r['image id']: (int(r['our label']), int(r['kaggle label'])) for r in csv.DictReader(open(G['grades']))}
    ids = [r['image_id'] for r in rows]
    keep, names, X, _ = LF.design(rows, 'gt0')
    yC = np.array([gr[i][0] for i in ids])
    yE = np.array([gr[i][1] for i in ids])
    XX, yy = np.vstack([X, X]), np.r_[yC, yE]
    f = LF.ord_fit(XX, yy)
    L = X @ f['beta']
    area = np.log1p(np.array([float(r['gt0_HE_permille']) for r in rows]))
    coef = [dict(feature=n, beta=b) for n, b in zip(names, f['beta'])] + \
           [dict(feature=f'theta_{j}|{j + 1}', beta=t) for j, t in enumerate(f['theta'][0])]
    p = os.path.join(folder, 'axis_L_coefs.csv')
    C.write_csv(p, coef)
    info = dict(types_kept=keep, n_features=len(names), n_images=len(ids), ll=f['ll'], conv=f['conv'],
                maxgrad=f['maxgrad'], coef_file=p, coef_sha256=C.sha(p), features_file=G['features'],
                features_sha256=C.sha(G['features']), grades_file=G['grades'])
    json.dump(info, open(os.path.join(folder, 'axis_L.json'), 'w'), indent=1)
    return dict(ids=ids, L=L, area_HE=area, yC=yC, yE=yE), info


def fit_judge(x, j, We):
    """Point fit (row 0 of We = ones) then replicates started at the point estimate."""
    p0, b0, c0, par0 = C.ord_positions(x, j, We[:1])
    x0 = {k: v[0] for k, v in par0.items()}
    pb, bb, cb, _ = C.ord_positions(x, j, We[1:], x0=x0)
    pos, beta, conv = np.vstack([p0, pb]), np.r_[b0, bb], np.r_[c0, cb]
    est = C.estimable(j, beta[0], conv[0])
    return dict(pos=pos, beta=beta, conv=conv, est=est)


def rep_task(args):
    """One (job, axis, split): fits for every judge / label set. -> list of unit results."""
    path, axis, rep, ax = args
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    Wb = C.boot_weights(meta)
    ev = z['idx_eval'][rep]
    x = ax[axis][ev]
    We = Wb[:, ev]
    y = z['y'].astype(int)
    fits = {('inst', 'none', 0): fit_judge(x, y[ev], We),
            ('EyePACS', 'none', 0): fit_judge(x, ax['yE'][ev], We),
            ('M0', 'none', 0): fit_judge(x, z['pred_M0'][rep].astype(int), We)}
    meths = [m for m in METHODS if m in meta['methods_labelled']]
    for li, (lb, dr) in enumerate(C.lsets(meta)):
        if lb in LABELS3:
            for m in meths:
                fits[(m, lb, dr)] = fit_judge(x, z[f'pred_{m}'][rep, li].astype(int), We)
    return (meta['job'], axis, rep), summarize_rep(fits)


def _sum_abs(d, S):
    """d (R, 4), S bool (4,) -> sum |d| over S per replicate, validity (finite)."""
    v = np.abs(d[:, S]).sum(1)
    return v


def summarize_rep(fits):
    """Per judge unit: d_k (point), D reps + validity; per method unit: dD reps + validity."""
    I = fits[('inst', 'none', 0)]
    M0 = fits[('M0', 'none', 0)]
    out = {}
    for key, f in fits.items():
        if key[0] == 'inst':
            continue
        d = f['pos'] - I['pos']
        S = f['est'] & I['est']
        D = _sum_abs(d, S)
        ok = f['conv'] & I['conv'] & np.isfinite(d[:, S]).all(1)
        r = dict(d_point=np.where(S, d[0], np.nan), S=S, D=D if S.any() else None, D_ok=ok,
                 beta=f['beta'][0], conv_point=bool(f['conv'][0]), est=f['est'])
        if key[0] in METHODS:
            Sp = I['est'] & M0['est'] & f['est']
            if Sp.any():
                dm = M0['pos'] - I['pos']
                r['dD'] = _sum_abs(dm, Sp) - _sum_abs(d, Sp)
                r['dD_ok'] = ok & M0['conv'] & np.isfinite(dm[:, Sp]).all(1)
            else:
                r['dD'] = None
        out[key] = r
    out[('inst', 'none', 0)] = dict(est=I['est'], beta=I['beta'][0], conv_point=bool(I['conv'][0]))
    return out


def verdict(lo, hi):
    return 'recalibration moves the lesion criterion toward the site labels' if lo > 0 else 'moves away from the site labels' if hi < 0 else 'difference unclear'


def aggregate(units):
    """units: list of unit dicts (same judge, label, over splits x draws) -> summary incl. replicate arrays."""
    r = {}
    dp = np.array([u['d_point'] for u in units])
    for k in range(K - 1):
        col = dp[:, k]
        r[f'd{k + 1}_mean'] = float(np.nanmean(col)) if np.isfinite(col).any() else np.nan
        r[f'd{k + 1}_n_excluded'] = int((~np.isfinite(col)).sum())
    Du = [u for u in units if u['D'] is not None]
    r['n_units'] = len(units)
    r['D_n_units'] = len(Du)
    r['D_reps'] = np.mean([u['D'] for u in Du], 0) if Du else None
    r['D_ok'] = np.all([u['D_ok'] for u in Du], 0) if Du else None
    if 'dD' in units[0]:
        dU = [u for u in units if u['dD'] is not None]
        r['dD_n_units'] = len(dU)
        r['dD_n_empty'] = len(units) - len(dU)
        r['dD_reps'] = np.mean([u['dD'] for u in dU], 0) if dU else None
        r['dD_ok'] = np.all([u['dD_ok'] for u in dU], 0) if dU else None
    r['beta_point_mean'] = float(np.mean([u['beta'] for u in units]))
    r['n_point_nonconv'] = int(sum(not u['conv_point'] for u in units))
    return r


def ci_fields(prefix, reps, ok):
    if reps is None:
        return {f'{prefix}': np.nan, f'{prefix}_lo': np.nan, f'{prefix}_hi': np.nan, f'{prefix}_boot_dropped': ''}
    valid = ok[1:] & np.isfinite(reps[1:])
    lo, hi = C.pct(reps[1:][valid])
    return {prefix: float(reps[0]), f'{prefix}_lo': lo, f'{prefix}_hi': hi,
            f'{prefix}_boot_dropped': int((~valid).sum()), f'{prefix}_point_valid': bool(ok[0])}


def rows_from(agg, base):
    rows = []
    for (judge, lb), a in sorted(agg.items()):
        r = dict(base, judge=judge, label=lb, **{k: v for k, v in a.items() if not k.endswith(('_reps', '_ok'))})
        r.update(ci_fields('D', a['D_reps'], a['D_ok']))
        if 'dD_reps' in a:
            r.update(ci_fields('dD', a['dD_reps'], a['dD_ok']))
            r['verdict'] = verdict(r['dD_lo'], r['dD_hi']) if a['dD_reps'] is not None else 'not estimable'
        rows.append(r)
    return rows


def combine(aggs):
    """Mean over jobs (same judge / label keys); replicate dropped if invalid in any job."""
    out = {}
    for key in set.intersection(*[set(a) for a in aggs]):
        parts = [a[key] for a in aggs]
        r = {}
        for k in parts[0]:
            if k.endswith('_reps') or k.endswith('_ok'):
                continue
            vals = [p[k] for p in parts]
            r[k] = float(np.nanmean(vals)) if k.startswith('d') and k.endswith('_mean') else \
                (int(np.sum(vals)) if isinstance(vals[0], (int, np.integer)) else float(np.mean(vals)))
        for pre in ('D', 'dD'):
            if f'{pre}_reps' in parts[0]:
                if any(p[f'{pre}_reps'] is None for p in parts):
                    r[f'{pre}_reps'], r[f'{pre}_ok'] = None, None
                else:
                    r[f'{pre}_reps'] = np.mean([p[f'{pre}_reps'] for p in parts], 0)
                    r[f'{pre}_ok'] = np.all([p[f'{pre}_ok'] for p in parts], 0)
        out[key] = r
    return out


def stage_run(procs):
    folder = os.path.join(G['out'], 'task3')
    C.take_lock(folder, synthetic=G['synthetic'])
    t0 = C.now()
    ax, info = build_axes(folder)
    _, jobs = C.jobs_from_config(G['cfg_path'])
    paths = []
    for jd in jobs:
        s, bb, hd, src, t = jd['job']
        p = os.path.join(G['per_image'], C.jkey(jd['job']) + '.npz')
        if t == TARGET and os.path.exists(p):
            paths.append(p)
    # align axes to each job's image order; check institution label = consensus
    pos = {i: k for k, i in enumerate(ax['ids'])}
    tasks, align = [], {}
    for p in paths:
        z = np.load(p)
        idx = np.array([pos[iid(q)] for q in z['images']])
        assert np.array_equal(z['y'].astype(int), ax['yC'][idx]), 'institution label != consensus'
        a = dict(L=ax['L'][idx], area_HE=ax['area_HE'][idx], yE=ax['yE'][idx])
        align[p] = a
        for axis in AXES:
            tasks += [(p, axis, rep, a) for rep in range(z['idx_eval'].shape[0])]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        with Pool(procs) as pool:
            res = pool.map(rep_task, tasks, chunksize=1)
    units = {}
    for (job, axis, rep), out in res:
        for (judge, lb, dr), u in out.items():
            if judge == 'inst':
                units.setdefault((tuple(job), axis, 'inst_est'), []).append(u)
                continue
            units.setdefault((tuple(job), axis, (judge, lb)), []).append(u)
    per_job = {}
    rows, est_rows = [], []
    for (job, axis, key), us in units.items():
        if key == 'inst_est':
            e = np.array([u['est'] for u in us])
            est_rows.append(dict(zip(['setting', 'backbone', 'head', 'source', 'target'], job), axis=axis,
                                 **{f'inst_est_{k + 1}': int(e[:, k].sum()) for k in range(K - 1)}, n_splits=len(us),
                                 inst_point_nonconv=int(sum(not u['conv_point'] for u in us))))
            continue
        per_job.setdefault((job, axis), {})[key] = aggregate(us)
    for (job, axis), agg in sorted(per_job.items()):
        rows += rows_from(agg, dict(zip(['setting', 'backbone', 'head', 'source', 'target'], job), axis=axis))
    C.write_csv(os.path.join(folder, 'per_job.csv'), rows)
    C.write_csv(os.path.join(folder, 'institution_estimable.csv'), est_rows)
    cell_rows = []
    cells = {}
    for (job, axis), agg in per_job.items():
        cells.setdefault((C.cell_of(job), axis), []).append((job, agg))
    for (cell, axis), its in sorted(cells.items()):
        subs = [('all sources', its)]
        if cell[0] == 'S1':
            subs.append(('sources without FGADR', [it for it in its if it[0][3] != 'FGADR']))
        for sub, ii in subs:
            cell_rows += rows_from(combine([a for _, a in ii]), dict(setting=cell[0], backbone=cell[1], head=cell[2],
                                                                      axis=axis, subset=sub, n_jobs=len(ii)))
    C.write_csv(os.path.join(folder, 'per_cell.csv'), cell_rows)
    json.dump(dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, n_jobs=len(paths), jobs=paths, axis=info,
                   n_boot=C.N_BOOT, labels=LABELS3, methods=METHODS),
              open(os.path.join(folder, 'manifest.json'), 'w'), indent=1)
    print('task3 done', len(paths))


def make_synthetic(procs):
    """Random features / grades for the synthetic per-image files made by deploy_analysis.py synthetic_all."""
    rng = np.random.default_rng(1)
    z = np.load(os.path.join(G['per_image'], 'S1__resnet50__ce__APTOS__RLDR.npz'))
    ids = sorted({iid(p) for f in os.listdir(G['per_image']) if f.endswith('__RLDR.npz')
                  for p in np.load(os.path.join(G['per_image'], f))['images']})
    y = {iid(p): int(v) for p, v in zip(z['images'], z['y'])}
    frows, grows = [], []
    for i in ids:
        g = y.get(i, int(rng.integers(0, K)))
        r = dict(image_id=i)
        for s in LF.TYPES:
            n = int(rng.poisson(g * 1.5)) if rng.random() < 0.3 + 0.15 * g else 0
            r.update({f'gt0_{s}_pres': int(n > 0), f'gt0_{s}_n': n, f'gt0_{s}_permille': float(n * rng.uniform(0, 3))})
        frows.append(r)
        grows.append({'image id': i, 'our label': g, 'kaggle label': int(np.clip(g + rng.integers(-1, 2), 0, 4))})
    G['features'] = os.path.join(G['out'], 'syn_features.csv')
    G['grades'] = os.path.join(G['out'], 'syn_grades.csv')
    C.write_csv(G['features'], frows)
    C.write_csv(G['grades'], grows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--config', default=C.CFG_DEFAULT)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    C.check_prereg()
    G.update(out=a.out, cfg_path=a.config)
    if a.stage == 'synthetic':
        assert not a.out.startswith(C.SSD)
        G.update(synthetic=True, per_image=os.path.join(a.out, 'per_image'),
                 cfg_path=os.path.join(a.out, 'synthetic_config.json'))
        make_synthetic(a.procs)
    else:
        assert a.out == C.OUT
    stage_run(a.procs)


if __name__ == '__main__':
    main()
