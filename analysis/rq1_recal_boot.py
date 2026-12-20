"""public_sites_v1 task 1 (summaries): calibration benchmark with split-inclusive CIs, from the per-image files of rq1_recal_run.py.

Per job and evaluation unit (split for label-free methods; split x draw for k labels; split for half; DDR: one
split, draws), weighted by the per_image_lesion image weights of replicate b (row 0 = point):
  bAcc, referral sens / spec, attainment indicator (sens > 0.85 and spec > 0.825), net benefit at 0.05 / 0.10 /
  0.20 of fixed decisions (M*, T0) and of threshold rules P0 / P5 / P5b (P(>=2) >= pt), mAUC of E before
  retraining and after (M5 / M5b), and differences (method - M0 of the same split; NB - P0 NB; mAUC post - pre).
Split-inclusive replicate b: units resampled with counts c (seed [20260931, code, dom_idx, label]),
statistic = sum_u c_u m_u(b) / sum_u c_u over units with a finite value. Image-only: all units, c = 1.
Cells (setting x backbone x head x target group) average the replicates over targets (never over backbones).
Decision curves (0.01-0.50) are point estimates (mean over units).

  $E python analysis/rq1_recal_boot.py run --procs 40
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

import rq1_deploy_rules as DA  # noqa: E402  (unchanged; t_threshold, PTS, REP_PTS)

K = C.K
PTS, REP_PTS, REP_IDX = DA.PTS, DA.REP_PTS, DA.REP_IDX
SENS_T, SPEC_T = DA.SENS_T, DA.SPEC_T
G = dict(out=C.OUT, synthetic=False)
LABS = ['k1', 'k5', 'k10', 'k20', 'half']


def _mauc(s, yv, We):
    auc = np.column_stack([C.DEP.wauc(s, yv >= k, We) for k in range(1, K)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(auc, 1)


def unit_values(z, meta):
    """-> lf {(strategy, metric): (R, B+1)}, lab {(strategy, metric): (R, NL, B+1)}, curves (point, 50 pts)."""
    y = z['y'].astype(int)
    Wb = C.img_weights(meta)
    nb1 = Wb.shape[0]
    P0 = C.p2(z['probs_pre'])
    E = z['score_E'].astype(np.float64)
    Rn = meta['n_split']
    ls = C.lsets_of(meta)
    NL = len(ls)
    ce = meta['head'] == 'ce'
    wr = PTS / (1 - PTS)
    lf, lab, cur = {}, {}, {}

    def put_lf(key, rep, v):
        lf.setdefault(key, np.full((Rn, nb1), np.nan))[rep] = v

    def put_lab(key, rep, li, v):
        lab.setdefault(key, np.full((Rn, NL, nb1), np.nan))[rep, li] = v

    def put_cur(key, rep, li, v):
        cur.setdefault(key, np.full((Rn, NL if li is not None else 1, 50), np.nan))[rep, 0 if li is None else li] = v

    for rep in range(Rn):
        ev = np.where(z['eval_mask'][rep])[0]
        yv, We = y[ev], Wb[:, ev]
        pos = yv >= 2
        posf, negf = pos.astype(float), (~pos).astype(float)
        nw, npos, nneg = We.sum(1), We @ posf, We @ negf
        ycols = np.column_stack([yv == c for c in range(K)]).astype(float)
        ny = We @ ycols                                                       # (B+1, 5)
        dec = []                                                               # (kind, method, li, pred or None, ref)
        for m in meta['methods_labelfree']:
            p = z[f'pred_{m}'][rep][ev].astype(int)
            dec.append((m, None, p, p >= 2))
        for li in range(NL):
            for m in meta['methods_labelled']:
                p = z[f'pred_{m}'][rep, li][ev].astype(int)
                dec.append((m, li, p, p >= 2))
            item = C.labelled_items(z, meta, rep, li)
            dec.append(('T0', li, None, P0[ev] >= DA.t_threshold(P0[item], y[item] >= 2)))
        cols = []
        for m, li, p, r in dec:
            cc = [pos & r, ~pos & r]
            if p is not None:
                cc += [(yv == c) & (p == c) for c in range(K)]
            cols.append(np.column_stack(cc))
        A = np.hstack(cols).astype(float)
        CW = We @ A
        off = 0
        with np.errstate(invalid='ignore', divide='ignore'):
            for m, li, p, r in dec:
                w = 2 + (K if p is not None else 0)
                cw = CW[:, off:off + w]
                off += w
                tp, fp = cw[:, 0], cw[:, 1]
                sens, spec = tp / npos, (nneg - fp) / nneg
                v = dict(sens=sens, spec=spec,
                         success=np.where(np.isfinite(sens) & np.isfinite(spec),
                                          ((sens > SENS_T) & (spec > SPEC_T)).astype(float), np.nan))
                for j, pt in zip(REP_IDX, REP_PTS):
                    v[f'nb_{pt}'] = tp / nw - fp / nw * wr[j]
                if p is not None:
                    rec = np.where(ny > 0, cw[:, 2:] / ny, np.nan)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)
                        v['bacc'] = np.nanmean(rec, 1)
                for k2, x in v.items():
                    if li is None:
                        put_lf((m, k2), rep, x)
                    else:
                        put_lab((m, k2), rep, li, x)
                n = float(len(ev))
                ptp, pfp = float((pos & r).sum()), float((~pos & r).sum())
                put_cur(m, rep, li, np.full(50, ptp / n) - pfp / n * wr)
        # treat-all and threshold rules
        for j, pt in zip(REP_IDX, REP_PTS):
            put_lf(('all', f'nb_{pt}'), rep, npos / nw - nneg / nw * wr[j])
        n = float(len(ev))
        put_cur('all', rep, None, np.full(50, posf.sum() / n) - negf.sum() / n * wr)
        sc = [('P0', None, P0[ev])]
        if ce:
            for li in range(NL):
                for m in C.PROB:
                    sc.append(('P' + m[1:], li, z[f'P2_{m}'][rep, li][ev].astype(np.float64)))
        for name, li, s in sc:
            ref = s[:, None] >= PTS[None, :]
            tp, fp = (ref & pos[:, None]).sum(0), (ref & ~pos[:, None]).sum(0)
            put_cur(name, rep, li, tp / n - fp / n * wr)
            rr = ref[:, REP_IDX]
            cw = We @ np.hstack([rr & pos[:, None], rr & ~pos[:, None]]).astype(float)
            for jj, (j, pt) in enumerate(zip(REP_IDX, REP_PTS)):
                x = cw[:, jj] / nw - cw[:, 3 + jj] / nw * wr[j]
                if li is None:
                    put_lf((name, f'nb_{pt}'), rep, x)
                else:
                    put_lab((name, f'nb_{pt}'), rep, li, x)
        # order quality
        put_lf(('pre', 'mauc'), rep, _mauc(E[ev], yv, We))
        if ce:
            for li in range(NL):
                for m in C.PROB:
                    put_lab((m, 'mauc'), rep, li, _mauc(z[f'E_{m}'][rep, li][ev].astype(np.float64), yv, We))
    return lf, lab, cur


DIFF = {'bacc': ('M0', 'bacc'), 'sens': ('M0', 'sens'), 'spec': ('M0', 'spec'), 'mauc': ('pre', 'mauc')}


def job_reps(path):
    """-> meta, rows (per target), reps {(strategy, label, metric): (2, B+1)}, curves {(strategy, label): (50,)}"""
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    lf, lab, cur = unit_values(z, meta)
    ls = C.lsets_of(meta)
    reps = {}

    def add(key, M, label):
        s, i = C.both_ci(M, meta, label)
        reps[key] = np.stack([s, i]).astype(np.float64)

    for (st, met), M in lf.items():
        add((st, 'none', met), M, 'none')
        if met.startswith('nb_') and st != 'P0':
            add((st, 'none', 'd' + met), M - lf[('P0', met)], 'none')
        if met in DIFF and DIFF[met][0] != st and (DIFF[met][0], DIFF[met][1]) in lf:
            add((st, 'none', 'd_' + met), M - lf[DIFF[met]], 'none')
    for L in LABS:
        us = C.units(meta, L)
        if not us:
            continue
        ri = np.array([r for r, _ in us])
        li = np.array([l for _, l in us])
        for (st, met), M in lf.items():               # label-free values on this label's unit grid
            if st in ('M0', 'pre', 'P0', 'all') or st in meta['methods_labelfree']:
                add((st, L, met), M[ri], L)
        for (st, met), M in lab.items():
            U = M[ri, li]
            add((st, L, met), U, L)
            if met.startswith('nb_'):
                add((st, L, 'd' + met), U - lf[('P0', met)][ri], L)
            elif met in DIFF and DIFF[met] in lf:
                add((st, L, 'd_' + met), U - lf[DIFF[met]][ri], L)
    curves = {}
    for st, v in cur.items():
        if v.shape[1] == 1:
            curves[(st, 'none')] = np.nanmean(v[:, 0], 0)
        else:
            for L in LABS:
                sel = [i for i, (lb, _) in enumerate(ls) if lb == L]
                curves[(st, L)] = np.nanmean(v[:, sel].reshape(-1, 50), 0)
    curves[('none', 'none')] = np.zeros(50)
    rows = [row(meta['job'], k, v, len(C.units(meta, k[1]))) for k, v in sorted(reps.items())]
    return meta, rows, reps, curves


def verdict(metric, lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'not estimable'
    if metric in ('d_bacc', 'd_sens', 'd_spec'):
        return C.verdict_gain(lo, hi)
    if metric == 'd_mauc':
        return 'ordering improved' if lo > 0 else 'ordering worse' if hi < 0 else 'difference unclear'
    if metric.startswith('dnb_'):
        return 'net benefit differs (+)' if lo > 0 else 'net benefit differs (-)' if hi < 0 else 'difference unclear'
    return ''


def row(job, key, v, n_units):
    st, L, met = key
    lo, hi = C.pct(v[0, 1:])
    lo_i, hi_i = C.pct(v[1, 1:])
    w_s, w_i = hi - lo, hi_i - lo_i
    return dict(zip(C.JOBF, job), strategy=st, label=L, metric=met, estimate=float(v[0, 0]), lo=lo, hi=hi,
                lo_image_only=lo_i, hi_image_only=hi_i,
                width_ratio=float(w_s / w_i) if np.isfinite(w_i) and w_i > 0 else np.nan,
                n_units=n_units, n_rep_dropped=int((~np.isfinite(v[0, 1:])).sum()), verdict=verdict(met, lo, hi),
                note='one unit: both intervals equal' if n_units == 1 else '')


def cell_keys(job):
    s, bb, hd, src, t = job
    g = C.summary_group(job)
    keys = [(s, bb, hd, g, 'with FGADR')]
    if g.startswith('GDRBench') and t != 'FGADR':
        keys.append((s, bb, hd, g, 'without FGADR'))
    return keys


def stage_run(procs, per_target_json):
    folder = os.path.join(G['out'], 'task1', 'summary')
    C.take_lock(folder, synthetic=G['synthetic'])
    t0 = C.now()
    res = json.load(open(per_target_json))
    per, curve_rows, acc = [], [], {}
    with Pool(procs) as pool:
        for meta, rows, reps, curves in pool.imap_unordered(job_reps, [r['npz'] for r in res]):
            per += rows
            jb = dict(zip(C.JOBF, meta['job']))
            curve_rows += [{**jb, 'strategy': s, 'label': L, **{f'pt_{p:.2f}': x for p, x in zip(PTS, v)}}
                           for (s, L), v in sorted(curves.items())]
            for ck in cell_keys(meta['job']):
                a = acc.setdefault(ck, dict(n=0, reps={}, curves={}, targets=[]))
                a['n'] += 1
                a['targets'].append(f"{meta['job'][3]}->{meta['job'][4]}")
                for k, v in reps.items():
                    if k in a['reps']:
                        a['reps'][k][0] += v
                        a['reps'][k][1] += 1
                    else:
                        a['reps'][k] = [v.copy(), 1]
                for k, v in curves.items():
                    if k in a['curves']:
                        a['curves'][k][0] += v
                        a['curves'][k][1] += 1
                    else:
                        a['curves'][k] = [v.copy(), 1]
    # in-sample optimum (point only) from calib_run
    ins = []
    for r in res:
        for m, met in r['insample'].items():
            ins.append({**dict(zip(C.JOBF, r['job'])), 'method': m, 'bacc_insample': met['bacc'],
                        'ref_sens_insample': met['ref_sens'], 'ref_spec_insample': met['ref_spec']})
    C.write_csv(os.path.join(folder, 'per_target.csv'), sorted(per, key=lambda r: tuple(str(r[k]) for k in C.JOBF)))
    C.write_csv(os.path.join(folder, 'curves_per_target.csv'), curve_rows)
    C.write_csv(os.path.join(folder, 'insample_per_target.csv'), ins)
    cell_rows, cell_curves, cell_reps = [], [], {}
    for ck, a in sorted(acc.items()):
        base = dict(setting=ck[0], backbone=ck[1], head=ck[2], target_group=ck[3], subset=ck[4], n_targets=a['n'])
        for k, (sm, cnt) in sorted(a['reps'].items()):
            if cnt != a['n']:
                continue
            v = sm / cnt
            r = row(['', '', '', '', ''], k, v, '')
            for f in C.JOBF:
                r.pop(f)
            cell_rows.append({**base, **r})
            cell_reps['|'.join(ck) + '||' + '|'.join(k)] = v.astype(np.float32)
        for (s, L), (sm, cnt) in sorted(a['curves'].items()):
            if cnt == a['n']:
                cell_curves.append({**base, 'strategy': s, 'label': L, **{f'pt_{p:.2f}': x for p, x in
                                                                          zip(PTS, sm / cnt)}})
        im = [x for x in ins if (x['setting'], x['backbone'], x['head']) == ck[:3] and
              f"{x['source']}->{x['target']}" in a['targets']]
        for m in sorted({x['method'] for x in im}):
            v = [x['bacc_insample'] for x in im if x['method'] == m]
            if len(v) == a['n']:
                cell_rows.append({**base, 'strategy': m, 'label': 'insample', 'metric': 'bacc',
                                  'estimate': float(np.mean(v)), 'note': 'point estimate only'})
    C.write_csv(os.path.join(folder, 'per_cell.csv'), cell_rows)
    C.write_csv(os.path.join(folder, 'curves_per_cell.csv'), cell_curves)
    np.savez_compressed(os.path.join(folder, 'cell_reps.npz'), **cell_reps)
    # DDRs sensitivity: verdict changes vs DDR
    ch = []
    for r in cell_rows:
        if r['target_group'] != 'DDRs' or not r.get('verdict'):
            continue
        m = [x for x in cell_rows if x['target_group'] == 'DDR' and all(x[k] == r[k] for k in
             ('setting', 'backbone', 'head', 'subset', 'strategy', 'label', 'metric'))]
        if m and m[0].get('verdict') != r['verdict']:
            ch.append(dict(setting=r['setting'], backbone=r['backbone'], head=r['head'], strategy=r['strategy'],
                           label=r['label'], metric=r['metric'], DDR=m[0]['verdict'], DDRs=r['verdict'],
                           DDR_est=m[0]['estimate'], DDRs_est=r['estimate']))
    C.write_csv(os.path.join(folder, 'ddrs_verdict_changes.csv'), ch or [dict(note='none')])
    json.dump(dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, n_jobs=len(res), n_boot=C.N_BOOT,
                   unit_seed=C.UNIT_SEED, img_seed=C.IMG_SEED, pts=PTS.tolist(), rep_pts=REP_PTS,
                   script_sha256=C.sha(os.path.abspath(__file__))),
              open(os.path.join(folder, 'manifest.json'), 'w'), indent=1)
    print('task1 summary done', len(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    C.check_prereg()
    if a.stage == 'synthetic':
        assert not a.out.startswith(C.SSD)
        G.update(out=a.out, synthetic=True)
    else:
        assert a.out == C.OUT
    stage_run(a.procs, os.path.join(a.out, 'task1', 'per_target.json'))


if __name__ == '__main__':
    main()
