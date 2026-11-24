"""public_sites_v1 task 3: per-judge lesion-criterion distance D (deploy_lesion task 3 method) with split-inclusive CIs.

3-1 Retinal-Lesions: axis L = deploy_lesion axis_L_coefs.csv (fixed) applied to the 18 per_image_lesion gt0 features. Judges EyePACS,
    M0 (label-free), M2, M3, M4b, M5b (CE) at k20 / half, read from the task-1 per-image files of every model with
    target RLDR (S1, S2 lodo-RLDR, S3 crossval). Main D = 4 boundaries; D over 1|2, 2|3, 3|4 also saved.
3-2 DDR: L_DDR = cumulative logit of DDR grade 1-4 on the 12 DDR lesion features (deploy_lesion 5-3 step 3, LF.K = 4),
    fitted once on the 754 lesion images. Evaluation = the 754 images; calibration candidates = DDR cal minus
    the 754. Methods refitted (per_image_lesion fit_all) on k20 shots B.draw_shots(y, cal', 20, 0, 6, rep=1, draw 0..19) and
    on all remaining candidates (auxiliary, 1 unit). Boundaries 1|2, 2|3, 3|4 only. Sensitivity: box counts.

Per judge fit, replicate weights = image weights (row 0 = point); estimable boundaries fixed on the point fit
(deploy_lesion rule). Split-inclusive replicate b = count-weighted mean over units with a D (task-1 unit counts);
replicate dropped if invalid in any unit; image-only CI (all units, count 1) saved alongside.

  $E python analysis/rq4_lesion_distance.py run --procs 40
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
import warnings
from multiprocessing import Pool

import numpy as np

import lib_public as C  # noqa: E402

import rq4_lesion_criteria as LC  # noqa: E402  (unchanged: fit_judge, summarize_rep, METHODS)
import rq3_ddr_lesions as DL  # noqa: E402  (unchanged: design)

LF = LC.LF
B, R = C.B, C.R
K = C.K
AXIS_L = os.path.join(C.deploy_lesion, 'task3', 'axis_L_coefs.csv')
PER_IMAGE_FEAT = os.path.join(C.per_image_lesion, 'task2', 'features.csv')
SHA3 = {AXIS_L: 'cec5556e95fae855f0a589c3b8fd47cde45f77bd5643059c1385164fadc7e085',
        PER_IMAGE_FEAT: '9f9ab874b522b27af3c206fb724e5343edece7a1ba9ab80b259c2176325c9c2a'}
READER_COEFS = os.path.join(C.deploy_lesion, 'task5', 'reader_coefs.csv')
LABELS3 = ['k20', 'half']
METHODS = LC.METHODS
DDR_CODE, DDR_DI = 32, 6
G = dict(out=C.OUT, synthetic=False, cfg=None)
AX = {}


def verdict(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'not estimable'
    return 'moves toward the site criterion' if lo > 0 else 'moves away from the site criterion' if hi < 0 else 'difference unclear'


def mask0(fits):
    """Same fits with boundary 0|1 marked not estimable (3-boundary D)."""
    return {k: dict(f, est=f['est'] & np.array([False, True, True, True])) for k, f in fits.items()}


def summarize(fits):
    """-> {'D4': summarize_rep(fits), 'D3': summarize_rep(boundaries 1|2..3|4)}"""
    return dict(D4=LC.summarize_rep(fits), D3=LC.summarize_rep(mask0(fits)))


# ------------------------------------------------------------------ 3-1 Retinal-Lesions
def rl_axis():
    if G['synthetic']:
        return None
    for p, h in SHA3.items():
        assert C.sha(p) == h, f'input changed: {p}'
    ids, rows, y = LF.load_table()
    keep, names, X, _ = LF.design(rows, 'gt0')
    cf = {r['feature']: float(r['beta']) for r in C.read_csv(AXIS_L)}
    beta = np.array([cf[n] for n in names])
    assert len([k for k in cf if not k.startswith('theta')]) == len(names)
    return dict(ids=list(ids), L=X @ beta, yC=y['consensus'], yE=y['eyepacs'])


def rl_task(args):
    path, rep, L, yE = args
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    Wb = C.img_weights(meta)
    ev = np.where(z['eval_mask'][rep])[0]
    x, We, y = L[ev], Wb[:, ev], z['y'].astype(int)
    fits = {('inst', 'none', 0): LC.fit_judge(x, y[ev], We),
            ('EyePACS', 'none', 0): LC.fit_judge(x, yE[ev], We),
            ('M0', 'none', 0): LC.fit_judge(x, z['pred_M0'][rep][ev].astype(int), We)}
    for li, (lb, dr) in enumerate(C.lsets_of(meta)):
        if lb in LABELS3:
            for m in METHODS:
                if m in meta['methods_labelled']:
                    fits[(m, lb, li)] = LC.fit_judge(x, z[f'pred_{m}'][rep, li][ev].astype(int), We)
    return path, rep, summarize(fits)


# ------------------------------------------------------------------ aggregation
def unit_reps(us, field, n_units_all, code, di, label):
    """us: list (task-1 unit order) of unit dicts or None. -> split-incl reps, image-only reps, info."""
    vals = [u for u in us if u is not None and u.get(field) is not None]
    nb1 = C.N_BOOT + 1
    if not vals:
        return None, None, dict(n_units=n_units_all, n_units_with=0)
    M = np.full((len(us), nb1), np.nan)
    bad = np.zeros(nb1, bool)
    for i, u in enumerate(us):
        if u is not None and u.get(field) is not None:
            M[i] = u[field]
            bad |= ~u[f'{field}_ok'] | ~np.isfinite(u[field])
    c = C.unit_counts(len(us), code, di, label)
    s, im = C.reduce_units(M, c), C.reduce_units(M, np.ones_like(c))
    point_valid = not bad[0]
    bad[0] = False
    s[bad], im[bad] = np.nan, np.nan
    return s, im, dict(n_units=n_units_all, n_units_with=len(vals), boot_dropped=int(bad[1:].sum()),
                       point_valid=point_valid)


def ci_cols(pre, s, im):
    if s is None:
        return {pre: np.nan, f'{pre}_lo': np.nan, f'{pre}_hi': np.nan}
    lo, hi = C.pct(s[1:][np.isfinite(s[1:])])
    li, hi_i = C.pct(im[1:][np.isfinite(im[1:])])
    return {pre: float(s[0]), f'{pre}_lo': lo, f'{pre}_hi': hi, f'{pre}_lo_image_only': li,
            f'{pre}_hi_image_only': hi_i,
            f'{pre}_width_ratio': (hi - lo) / (hi_i - li) if hi_i - li > 0 else np.nan}


def job_summary(job, judge_units, code, di, base):
    """judge_units {(judge, label, dvar): list of unit dicts or None (task-1 unit order)} -> rows, reps."""
    rows, reps = [], {}
    for (judge, label, dvar), us in sorted(judge_units.items()):
        r = dict(base, judge=judge, label=label, D_type=dvar)
        ok_units = [u for u in us if u is not None]
        dp = np.array([u['d_point'] for u in ok_units]) if ok_units else np.full((1, K - 1), np.nan)
        for k in range(K - 1):
            col = dp[:, k]
            r[f'd{k}|{k + 1}_mean'] = float(np.nanmean(col)) if np.isfinite(col).any() else np.nan
        for field in ('D', 'dD'):
            if field == 'dD' and judge not in METHODS:
                continue
            s, im, info = unit_reps(us, field, len(us), code, di, label)
            r.update(ci_cols(field, s, im))
            r.update({f'{field}_{k}': v for k, v in info.items()})
            reps[(judge, label, dvar, field)] = s
        if judge in METHODS:
            r['verdict'] = verdict(r['dD_lo'], r['dD_hi'])
        rows.append(r)
    return rows, reps


def cell_rows(groups, base_keys):
    """groups {cell tuple: [(job, reps dict)]} -> rows; replicate kept only if finite in every job."""
    rows = []
    for cell, its in sorted(groups.items()):
        keys = set.intersection(*[set(k for k, v in r.items() if v is not None) for _, r in its])
        for key in sorted(keys):
            A = np.array([r[key] for _, r in its])
            v = A.mean(0)
            ok = np.isfinite(A).all(0)
            lo, hi = C.pct(v[1:][ok[1:]])
            judge, label, dvar, field = key
            row = dict(zip(base_keys, cell), judge=judge, label=label, D_type=dvar, quantity=field,
                       n_jobs=len(its), sources=';'.join(j[3] for j, _ in its), estimate=float(v[0]), lo=lo,
                       hi=hi, ci_type='split_inclusive', boot_dropped=int((~ok[1:]).sum()))
            if field == 'dD':
                row['verdict'] = verdict(lo, hi)
            rows.append(row)
    return rows


def judge_units_from(meta, results, dvars):
    """results {rep: summarize() output} -> {(judge, label, dvar): list in task-1 unit order}"""
    ls = C.lsets_of(meta)
    out = {}
    for dvar in dvars:
        for judge in ['EyePACS', 'M0']:
            out[(judge, 'none', dvar)] = [results[r][dvar].get((judge, 'none', 0)) for r, _ in C.units(meta, 'none')]
        for label in LABELS3:
            for m in METHODS:
                if m in meta['methods_labelled']:
                    out[(m, label, dvar)] = [results[r][dvar].get((m, label, li)) for r, li in C.units(meta, label)]
    return out


def run_rl(procs, folder):
    per_image = os.path.join(G['out'], 'task1', 'per_image')
    paths = sorted(os.path.join(per_image, f) for f in os.listdir(per_image) if f.endswith('__RLDR.npz'))
    ax = rl_axis()
    tasks, metas = [], {}
    for p in paths:
        z = np.load(p)
        meta = json.loads(str(z['meta']))
        metas[p] = meta
        if ax is None:   # synthetic: random axis and EyePACS labels
            rng = np.random.default_rng(len(metas))
            n = len(z['y'])
            L, yE = z['y'] + rng.standard_normal(n), np.clip(z['y'] + rng.integers(-1, 2, n), 0, 4)
        else:
            pos = {i: k for k, i in enumerate(ax['ids'])}
            idx = np.array([pos[os.path.splitext(os.path.basename(str(q)))[0]] for q in z['images']])
            assert np.array_equal(z['y'].astype(int), ax['yC'][idx]), 'institution label != consensus'
            L, yE = ax['L'][idx], ax['yE'][idx]
        tasks += [(p, rep, L, yE) for rep in range(meta['n_split'])]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        with Pool(procs) as pool:
            res = pool.map(rl_task, tasks, chunksize=1)
    byp = {}
    for p, rep, s in res:
        byp.setdefault(p, {})[rep] = s
    rows, groups, est = [], {}, []
    for p in paths:
        meta = metas[p]
        job = tuple(meta['job'])
        ju = judge_units_from(meta, byp[p], ('D4', 'D3'))
        base = {**dict(zip(C.JOBF, job)), 'set': 'Retinal-Lesions', 'axis': 'L', 'fgadr_trained': job[3] == 'FGADR'}
        r, reps = job_summary(job, ju, meta['set_code'], meta['dom_idx'], base)
        rows += r
        e = np.array([byp[p][rep]['D4'][('inst', 'none', 0)]['est'] for rep in range(meta['n_split'])])
        est.append({**dict(zip(C.JOBF, job)), **{f'inst_est_{k}|{k + 1}': int(e[:, k].sum()) for k in range(K - 1)},
                    'n_splits': len(e)})
        s, bb, hd = job[:3]
        if not (s == 'S1' and job[3] == 'FGADR'):
            groups.setdefault((s, bb, hd, 'without FGADR-trained' if s == 'S1' else 'all models'), []).append((job, reps))
        if s == 'S1':
            groups.setdefault((s, bb, hd, 'with FGADR-trained'), []).append((job, reps))
    C.write_csv(os.path.join(folder, 'rl_per_job.csv'), rows)
    C.write_csv(os.path.join(folder, 'rl_per_cell.csv'),
                [dict(r, set='Retinal-Lesions', axis='L') for r in
                 cell_rows(groups, ['setting', 'backbone', 'head', 'subset'])])
    C.write_csv(os.path.join(folder, 'rl_institution_estimable.csv'), est)
    return dict(n_jobs=len(paths))


# ------------------------------------------------------------------ 3-2 DDR
def ddr_axes(folder):
    if G['synthetic']:
        return None
    rows = DL_rows()
    y = np.array([int(r['off_grade']) for r in rows]) - 1
    out, info = {}, {}
    ref = {r['feature']: float(r['beta_std']) for r in C.read_csv(READER_COEFS) if r['variant'] == 'main'}
    for var, ck in (('components', 'n'), ('boxes', 'boxes')):
        keep, names, X, _ = DL.design(rows, ck)
        LF.K = 4   # grades 1-4 -> 0-3, as deploy_lesion 5-3
        try:
            f = LF.ord_fit(X, y)
        finally:
            LF.K = 5
        cf = [dict(feature=n, beta=float(b)) for n, b in zip(names, f['beta'])] + \
             [dict(feature=f'theta_{j + 1}|{j + 2}', beta=float(t)) for j, t in enumerate(np.ravel(f['theta']))]
        p = os.path.join(folder, f'axis_L_DDR_{var}_coefs.csv')
        C.write_csv(p, cf)
        info[var] = dict(file=p, sha256=C.sha(p), conv=bool(f['conv']), ll=float(f['ll']), types=keep,
                         max_abs_diff_vs_deploy_reader_main=max(abs(c['beta'] - ref[c['feature']]) for c in cf
                                                              if c['feature'] in ref) if var == 'components' else None)
        out[var] = X @ f['beta']
    out['paths'] = [r['gdr_path'] for r in rows]
    out['y'] = y + 1
    return out, info


def DL_rows():
    rows = [r for r in C.read_csv(C.DDR_FEATURES) if r['gdr_cls'] in ('identical', 'same_photo_altered')
            and r['gdr_group_conflict'] == 'False' and r['gdr_use'] == 'main']
    assert len(rows) == 754, len(rows)
    return rows


def _init(cfg, synthetic):
    G.update(cfg=cfg, synthetic=synthetic)
    if synthetic:
        import rq1_recal_run
        C.G['synthetic_loader'] = calib_run.synthetic_loader


def ddr_task(args):
    import torch
    torch.set_num_threads(B.TORCH_THREADS)
    jd, ax = args
    d, _ = C.load(G['cfg'], jd)
    d = R.prepare(d)
    y, E, keep = d['y'], d['E'], d['keep']
    if ax is None:   # synthetic: 120 non-zero-grade evaluation images, random axes
        rng = np.random.default_rng(3)
        ev = np.where(keep & (y >= 1))[0][:120]
        ax = dict(y=y[ev], components=y[ev] + rng.standard_normal(len(ev)),
                  boxes=y[ev] + rng.standard_normal(len(ev)))
    else:
        pos = {p: i for i, p in enumerate(d['rel'])}
        ev = np.array([pos[p] for p in ax['paths']])
        assert np.array_equal(y[ev], ax['y']), 'DDR grade != GDRBench grade'
    in_ev = np.zeros(len(y), bool)
    in_ev[ev] = True
    calp = np.where(d['is_cal'] & keep & ~in_ev)[0]
    n_ev_in_cal = int((d['is_cal'] & in_ev).sum())
    Wb = np.vstack([np.ones((1, len(ev))), R.boot_weights(len(ev), DDR_CODE, DDR_DI)])
    preds = {('M0', 'none', 0): B.label_free(d, E, ev, calp)['M0']}
    short = 0
    for dr in range(C.N_DRAW_DDR):
        item, sh = B.draw_shots(y, calp, 20, 0, DDR_DI, 1, dr)
        short += len(sh)
        out, _ = R.fit_all(d, E, item, ev)
        for m in METHODS:
            if m in out:
                preds[(m, 'k20', dr)] = out[m]
    out, _ = R.fit_all(d, E, calp, ev)
    for m in METHODS:
        if m in out:
            preds[(m, 'remaining', 0)] = out[m]
    res = {}
    for var in ('components', 'boxes'):
        x = ax[var]
        fits = {('inst', 'none', 0): LC.fit_judge(x, ax['y'], Wb)}
        for k, p in preds.items():
            fits[k] = LC.fit_judge(x, np.asarray(p).astype(int), Wb)
        res[var] = LC.summarize_rep(mask0(fits))
    return jd['job'], d['head'], res, dict(n_eval=len(ev), n_cal_candidates=len(calp), n_eval_in_cal=n_ev_in_cal,
                                           n_short_classes=short)


def run_ddr(procs, folder):
    cfg = G['cfg']
    ax, info = (None, {}) if G['synthetic'] else ddr_axes(folder)
    jobs = [jd for jd in C.expand(cfg) if jd['job'][4] == 'DDR']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        with Pool(procs, initializer=_init, initargs=(cfg, G['synthetic'])) as pool:
            res = pool.map(ddr_task, [(jd, ax) for jd in jobs], chunksize=1)
    rows, groups, counts = [], {}, []
    for job, head, r, cnt in res:
        job = tuple(job)
        counts.append({**dict(zip(C.JOBF, job)), **cnt})
        for var, s in r.items():
            ju = {('M0', 'none', var): [s.get(('M0', 'none', 0))]}
            for m in METHODS:
                if (m, 'k20', 0) in s:
                    ju[(m, 'k20', var)] = [s.get((m, 'k20', dr)) for dr in range(C.N_DRAW_DDR)]
                    ju[(m, 'remaining', var)] = [s.get((m, 'remaining', 0))]
            ju = {k: v for k, v in ju.items() if any(u is not None for u in v)}
            lab_of = {'none': 'none', 'k20': 'k20', 'remaining': 'half'}   # unit-count label numbers
            base = {**dict(zip(C.JOBF, job)), 'set': 'DDR', 'axis': 'L_DDR', 'count_variant': var,
                    'fgadr_trained': job[3] == 'FGADR'}
            rr, reps = [], {}
            for key, us in ju.items():
                r1, rp = _ddr_summary(job, key, us, base, lab_of[key[1]])
                rr += r1
                reps.update(rp)
            rows += rr
            s_, bb, hd = job[:3]
            cells = [(s_, bb, hd, 'without FGADR-trained' if s_ == 'S1' else 'all models', var)] if not (s_ == 'S1' and job[3] == 'FGADR') else []
            if s_ == 'S1':
                cells.append((s_, bb, hd, 'with FGADR-trained', var))
            for ck in cells:
                groups.setdefault(ck, []).append((job, reps))
    C.write_csv(os.path.join(folder, 'ddr_per_job.csv'), rows)
    cr = [dict(r, set='DDR', axis='L_DDR') for r in
          cell_rows(groups, ['setting', 'backbone', 'head', 'subset', 'count_variant'])]
    C.write_csv(os.path.join(folder, 'ddr_per_cell.csv'), cr)
    C.write_csv(os.path.join(folder, 'ddr_counts.csv'), counts)
    base = {tuple(r[k] for k in ('setting', 'backbone', 'head', 'subset', 'judge', 'label', 'quantity')): r
            for r in cr if r['count_variant'] == 'components'}
    ch = []
    for r in cr:
        k = tuple(r[k] for k in ('setting', 'backbone', 'head', 'subset', 'judge', 'label', 'quantity'))
        if r['count_variant'] == 'boxes' and r.get('verdict') and k in base and base[k].get('verdict') != r['verdict']:
            ch.append(dict(zip(('setting', 'backbone', 'head', 'subset', 'judge', 'label', 'quantity'), k),
                           components=base[k]['verdict'], boxes=r['verdict']))
    C.write_csv(os.path.join(folder, 'ddr_box_sensitivity_changes.csv'), ch or [dict(note='none')])
    return dict(n_jobs=len(jobs), axes=info)


def _ddr_summary(job, key, us, base, unit_label):
    judge, label, var = key
    r = dict(base, judge=judge, label=label, D_type='D3')
    ok_units = [u for u in us if u is not None]
    dp = np.array([u['d_point'] for u in ok_units])
    for k in range(1, K - 1):
        col = dp[:, k]
        r[f'd{k}|{k + 1}_mean'] = float(np.nanmean(col)) if np.isfinite(col).any() else np.nan
    reps = {}
    for field in ('D', 'dD'):
        if field == 'dD' and judge not in METHODS:
            continue
        s, im, info = unit_reps(us, field, len(us), DDR_CODE, DDR_DI, unit_label)
        r.update(ci_cols(field, s, im))
        r.update({f'{field}_{k}': v for k, v in info.items()})
        reps[(judge, label, 'D3', field)] = s
    if judge in METHODS:
        r['verdict'] = verdict(r['dD_lo'], r['dD_hi'])
        if len(us) == 1:
            r['note'] = 'one unit: both intervals equal'
    return [r], reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--part', choices=['rl', 'ddr', 'both'], default='both')
    a = ap.parse_args()
    C.check_prereg()
    if a.stage == 'synthetic':
        assert not a.out.startswith(C.SSD)
        import rq1_recal_run
        G.update(out=a.out, synthetic=True, cfg=calib_run.SYN_JOBS_CFG)
        C.G['synthetic_loader'] = calib_run.synthetic_loader
    else:
        assert a.out == C.OUT and a.part == 'both'
        C.check_inputs()
        G['cfg'] = C.load_config(C.CFG_DEFAULT)
    folder = os.path.join(G['out'], 'task3')
    C.take_lock(folder, synthetic=G['synthetic'])
    t0 = C.now()
    info = {}
    if a.part in ('rl', 'both'):
        info['rl'] = run_rl(a.procs, folder)
    if a.part in ('ddr', 'both'):
        info['ddr'] = run_ddr(a.procs, folder)
    json.dump(dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, n_boot=C.N_BOOT, labels=LABELS3,
                   methods=METHODS, script_sha256=C.sha(os.path.abspath(__file__)), **info),
              open(os.path.join(folder, 'manifest.json'), 'w'), indent=1, default=str)
    print('task3 done', info)


if __name__ == '__main__':
    main()
