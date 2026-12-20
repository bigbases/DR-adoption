"""public_sites_v1 task 5: pre-adjustment check. Before adjusting, estimate the gain of the method on the labelled
calibration images by stratified cross-validation; adjust only if the check says so.

Scope: task-1 models x unseen targets (S1 / S2 GDRBench + DDR; S3 DDR only), labels k5 / k10 / k20 / half,
methods M2 (main) and M4b. Per split x draw (unit):
  folds = min(5, smallest grade count in the label set); per grade the items (sorted) are permuted with
  rng([20260932, set code, dom_idx, split, label no., draw]) and dealt to folds in turn (model-independent).
  expected gain = bAcc(out-of-fold predictions) - bAcc(M0) on the labelled images; folds < 2 -> not checkable,
  default "adjust" (counted).
  rules: main gain > 0; aux1 gain > 0.02; aux2 2.5% lower bound of 200 bootstrap resamples of the labelled
  images (OOF and M0 together, rng([20260933, ...])) > 0.
  actual gain = bAcc(task-1 prediction of the method fitted on all labels) - bAcc(M0) on the evaluation images.
Strategies on the evaluation images: always fixed (M0), always adjust (method), check (method if adjust else M0).
Split-inclusive CIs (task-1 unit counts x image weights) of (check - always adjust) and (check - always fixed).
Same fitting calls as per_image_lesion fit_all (M2 midpoint boundaries; M4b WT.fit_bias_ce_w / WT.fit_bias_coral_w).

  $E python analysis/rq1_precheck.py run --procs 40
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

B, FC, FCE, WT = C.B, C.FC, C.FCE, C.WT
K = C.K
LABELS5 = ['k5', 'k10', 'k20', 'half']
METHODS5 = ['M2', 'M4b']
RULES = ['main', 'aux1', 'aux2']
N_AUX = 200
AUX1 = 0.02
G = dict(out=C.OUT, synthetic=False, cfg=None)


def in_scope(job):
    s, t = job[0], job[4]
    if t == 'DDRs':
        return False
    return t == 'DDR' if s == 'S3' else True


# ------------------------------------------------------------------ fitting (same calls as per_image_lesion fit_all)
def fit_predict(d, m, tr, te):
    y, E = d['y'], d['E']
    if m == 'M2':
        return FC.predict_with_boundaries(E[te], FC.estimate_boundaries_midpoint(E[tr], y[tr]))
    if d['head'] == 'ce':
        return FCE.predict_ce(d['X'][te], d['W'], WT.fit_bias_ce_w(d['W'], d['X'][tr], y[tr]))
    b = WT.fit_bias_coral_w(d['s'][tr], y[tr], d['b'])
    return ((d['s'][te][:, None] + b[None, :]) > 0).sum(1)


def bacc(y, p):
    """sklearn balanced_accuracy: mean recall over grades present in y."""
    r = [np.mean(p[y == c] == c) for c in range(K) if (y == c).any()]
    return float(np.mean(r))


def bacc_rows(y, p, idx):
    """idx (R, n) resample indices -> (R,) bAcc of each resample."""
    yy, pp = y[idx], p[idx]
    out = np.full(len(idx), np.nan)
    rec = []
    for c in range(K):
        m = yy == c
        n = m.sum(1)
        hit = (m & (pp == c)).sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            rec.append(np.where(n > 0, hit / n, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out[:] = np.nanmean(np.column_stack(rec), 1)
    return out


def folds_of(y_items, items, code, di, rep, li, draw):
    counts = [int((y_items == c).sum()) for c in range(K) if (y_items == c).any()]
    nf = min(5, min(counts))
    if nf < 2:
        return nf, None
    rng = np.random.default_rng([C.FOLD_SEED, code, di, rep, li, draw])
    fold = np.full(len(items), -1)
    for c in range(K):
        pos = np.where(y_items == c)[0]
        if len(pos) == 0:
            continue
        pos = pos[np.argsort(items[pos], kind='stable')]
        pos = pos[rng.permutation(len(pos))]
        fold[pos] = np.arange(len(pos)) % nf
    return nf, fold


def check_unit(d, m, items, m0_items, seed_key):
    """-> dict(nf, gain, aux2_lo, decisions {rule: adjust bool}, checkable)"""
    code, di, rep, li, draw = seed_key
    y_it = d['y'][items]
    nf, fold = folds_of(y_it, items, code, di, rep, li, draw)
    if fold is None:
        return dict(nf=nf, checkable=False, gain=np.nan, aux2_lo=np.nan, adjust={r: True for r in RULES})
    oof = np.full(len(items), -1)
    for f in range(nf):
        te = fold == f
        oof[te] = fit_predict(d, m, items[~te], items[te])
    gain = bacc(y_it, oof) - bacc(y_it, m0_items)
    rng = np.random.default_rng([C.AUX_SEED, code, di, rep, li, draw])
    idx = rng.integers(0, len(items), (N_AUX, len(items)))
    g = bacc_rows(y_it, oof, idx) - bacc_rows(y_it, m0_items, idx)
    lo = float(np.nanpercentile(g, 2.5)) if np.isfinite(g).any() else np.nan
    return dict(nf=nf, checkable=True, gain=float(gain), aux2_lo=lo,
                adjust=dict(main=gain > 0, aux1=gain > AUX1, aux2=bool(lo > 0)))


# ------------------------------------------------------------------ evaluation with weights
def wbacc(yv, p, We):
    """image-weighted bAcc per replicate row of We (B+1, n)."""
    ycols = np.column_stack([yv == c for c in range(K)]).astype(float)
    hit = np.column_stack([(yv == c) & (p == c) for c in range(K)]).astype(float)
    ny, nh = We @ ycols, We @ hit
    with np.errstate(invalid='ignore', divide='ignore'):
        rec = np.where(ny > 0, nh / ny, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(rec, 1)


def wsensspec(yv, p, We):
    pos, ref = yv >= 2, p >= 2
    with np.errstate(invalid='ignore', divide='ignore'):
        return (We[0] @ (pos & ref)) / (We[0] @ pos), (We[0] @ (~pos & ~ref)) / (We[0] @ ~pos)


def _init(cfg, synthetic):
    G.update(cfg=cfg, synthetic=synthetic)
    if synthetic:
        import rq1_recal_run
        C.G['synthetic_loader'] = calib_run.synthetic_loader


def run_job(args):
    import torch
    torch.set_num_threads(B.TORCH_THREADS)
    jd, path = args
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    d, _ = C.load(G['cfg'], jd)
    d = C.R.prepare(d)
    keep = d['keep']
    for k in ('y', 'X', 'E', 'raw', 'logits'):
        d[k] = d[k][keep]
    if d['head'] == 'coral':
        d['s'] = d['s'][keep]
    assert np.array_equal(d['y'], z['y'].astype(int)), 'per-image labels differ'
    y = d['y']
    code, di = meta['set_code'], meta['dom_idx']
    Wb = C.img_weights(meta)
    ls = C.lsets_of(meta)
    units_out = []      # per unit rows (point)
    reps = {}           # (method, label, rule, quantity) -> (U, B+1)
    for label in LABELS5:
        us = C.units(meta, label)
        for m in METHODS5:
            for rule in RULES:
                for q in ('check_minus_adjust', 'check_minus_fixed', 'check', 'adjust', 'fixed'):
                    reps[(m, label, rule, q)] = np.full((len(us), Wb.shape[0]), np.nan)
        m0_cache = {}
        for ui, (rep, li) in enumerate(us):
            ev = np.where(z['eval_mask'][rep])[0]
            yv, We = y[ev], Wb[:, ev]
            if rep not in m0_cache:
                p0 = z['pred_M0'][rep][ev].astype(int)
                m0_cache[rep] = (p0, wbacc(yv, p0, We), bacc(yv, p0), wsensspec(yv, p0, We))
            p0, b0, b0pt, ss0 = m0_cache[rep]
            items = C.labelled_items(z, meta, rep, li)
            draw = ls[li][1]
            m0_items = d['raw'][items].astype(int)
            for m in METHODS5:
                pm = z[f'pred_{m}'][rep, li][ev].astype(int)
                bm = wbacc(yv, pm, We)
                ck = check_unit(d, m, items, m0_items, (code, di, rep, C.LIDX[label], draw))
                actual = bacc(yv, pm) - b0pt
                ssm = wsensspec(yv, pm, We)
                row = {**dict(zip(C.JOBF, meta['job'])), 'label': label, 'method': m, 'split': rep, 'draw': draw,
                       'n_labelled': len(items), 'n_folds': ck['nf'], 'checkable': ck['checkable'],
                       'expected_gain': ck['gain'], 'aux2_lo': ck['aux2_lo'], 'actual_gain': actual,
                       'bacc_fixed': b0pt, 'bacc_adjust': bacc(yv, pm),
                       'sens_fixed': ss0[0], 'spec_fixed': ss0[1], 'sens_adjust': ssm[0], 'spec_adjust': ssm[1]}
                for rule in RULES:
                    a = ck['adjust'][rule]
                    bc = bm if a else b0
                    row[f'adjust_{rule}'] = a
                    row[f'agree_{rule}'] = a == (actual > 0)
                    row[f'bacc_check_{rule}'] = float(bc[0])
                    row[f'sens_check_{rule}'] = ssm[0] if a else ss0[0]
                    row[f'spec_check_{rule}'] = ssm[1] if a else ss0[1]
                    R_ = reps
                    R_[(m, label, rule, 'check_minus_adjust')][ui] = bc - bm
                    R_[(m, label, rule, 'check_minus_fixed')][ui] = bc - b0
                    R_[(m, label, rule, 'check')][ui] = bc
                    R_[(m, label, rule, 'adjust')][ui] = bm
                    R_[(m, label, rule, 'fixed')][ui] = b0
                units_out.append(row)
    # per target: split-inclusive replicates
    out_reps, rows = {}, []
    for (m, label, rule, q), M in reps.items():
        s, im = C.both_ci(M, meta, label)
        out_reps[(m, label, rule, q)] = s
        lo, hi = C.pct(s[1:])
        loi, hii = C.pct(im[1:])
        rows.append({**dict(zip(C.JOBF, meta['job'])), 'method': m, 'label': label, 'rule': rule, 'quantity': q,
                     'estimate': float(s[0]), 'lo': lo, 'hi': hi, 'lo_image_only': loi, 'hi_image_only': hii,
                     'n_units': M.shape[0], 'verdict': verdict(q, lo, hi)})
    return meta['job'], rows, units_out, out_reps


def verdict(q, lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'not estimable' if q.startswith('check_minus') else ''
    if q == 'check_minus_adjust':
        return 'check reduces loss' if lo > 0 else 'check increases loss' if hi < 0 else 'no difference'
    if q == 'check_minus_fixed':
        return 'check better than fixed' if lo > 0 else 'check worse than fixed' if hi < 0 else 'no difference'
    return ''


def cell_keys(job):
    s, bb, hd, src, t = job
    if t == 'DDR':
        return [(s, bb, hd, 'DDR', '-')]
    return [(s, bb, hd, 'GDRBench', 'with FGADR')] + ([(s, bb, hd, 'GDRBench', 'without FGADR')] if t != 'FGADR' else [])


def stage_run(procs):
    folder = os.path.join(G['out'], 'task5')
    C.take_lock(folder, synthetic=G['synthetic'])
    t0 = C.now()
    per_image = os.path.join(G['out'], 'task1', 'per_image')
    jobs = [jd for jd in C.expand(G['cfg']) if in_scope(jd['job'])]
    args = [(jd, os.path.join(per_image, C.jkey(jd['job']) + '.npz')) for jd in jobs]
    args = [a for a in args if os.path.exists(a[1])] if G['synthetic'] else args
    rows, units, acc = [], [], {}
    with Pool(procs, initializer=_init, initargs=(G['cfg'], G['synthetic'])) as pool:
        for job, r, u, reps in pool.imap_unordered(run_job, args):
            rows += r
            units += u
            for ck in cell_keys(job):
                a = acc.setdefault(ck, dict(n=0, reps={}, units=[]))
                a['n'] += 1
                a['units'] += u
                for k, v in reps.items():
                    a['reps'][k] = a['reps'].get(k, 0) + v
    cells = []
    for ck, a in sorted(acc.items()):
        base = dict(zip(('setting', 'backbone', 'head', 'target_group', 'subset'), ck), n_targets=a['n'])
        for (m, label, rule, q), sm in sorted(a['reps'].items()):
            v = sm / a['n']
            ok = np.isfinite(v[1:])
            lo, hi = C.pct(v[1:][ok])
            r = dict(base, method=m, label=label, rule=rule, quantity=q, estimate=float(v[0]), lo=lo, hi=hi,
                     ci_type='split_inclusive', boot_dropped=int((~ok).sum()), verdict=verdict(q, lo, hi))
            if q == 'check':
                tg = {}
                for u in a['units']:
                    if u['method'] == m and u['label'] == label and (u['setting'], u['backbone'], u['head']) == ck[:3]:
                        tg.setdefault(u['target'] + '|' + u['source'], []).append(u)
                ag = [np.mean([x[f'agree_{rule}'] for x in us]) for us in tg.values()]
                adj = [np.mean([x[f'adjust_{rule}'] for x in us]) for us in tg.values()]
                nck = sum(not x['checkable'] for us in tg.values() for x in us)
                r.update(agreement_rate=float(np.mean(ag)), adjust_rate=float(np.mean(adj)), n_not_checkable=nck,
                         sens_check=float(np.mean([np.mean([x[f'sens_check_{rule}'] for x in us]) for us in tg.values()])),
                         spec_check=float(np.mean([np.mean([x[f'spec_check_{rule}'] for x in us]) for us in tg.values()])))
            cells.append(r)
    C.write_csv(os.path.join(folder, 'per_target.csv'), rows)
    C.write_csv(os.path.join(folder, 'per_unit.csv'), units)
    C.write_csv(os.path.join(folder, 'per_cell.csv'), cells)
    json.dump(dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, n_jobs=len(args), n_boot=C.N_BOOT,
                   fold_seed=C.FOLD_SEED, aux_seed=C.AUX_SEED, n_aux=N_AUX, aux1=AUX1,
                   script_sha256=C.sha(os.path.abspath(__file__))),
              open(os.path.join(folder, 'manifest.json'), 'w'), indent=1)
    print('task5 done', len(args))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    C.check_prereg()
    if a.stage == 'synthetic':
        assert not a.out.startswith(C.SSD)
        import rq1_recal_run
        G.update(out=a.out, synthetic=True, cfg=calib_run.SYN_JOBS_CFG)
        C.G['synthetic_loader'] = calib_run.synthetic_loader
    else:
        assert a.out == C.OUT
        C.check_inputs()
        G['cfg'] = C.load_config(C.CFG_DEFAULT)
    stage_run(a.procs)


if __name__ == '__main__':
    main()
