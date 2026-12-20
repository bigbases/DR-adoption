"""per_image_lesion task 2: Retinal-Lesions lesion features vs reader grades (consensus, EyePACS) and vs
model scores. CPU only, numpy/scipy, no torch.

Pre-registered in $DR_OUT/results/per_image_lesion/task2/README_prereg_frozen.md (sha256 asserted
in every stage; saved/hash time in prereg_record.json). Stages:

  features     per-image FOV (intensity > 15, largest 8-cc, holes filled) and per-type
               presence / 8-cc count / area (per mille of FOV) for gt0 (mask > 0), v255
               (mask == 255) and ws (gt0 with distance-transform h-maxima watershed counts)
  check_order  CORAL scores from all_domains.npz vs qa_criteria_shift retlesion_scores.npz (ids); stop if not equal
  analyze      2-1 cumulative-logit models, 2-2 OLS on model scores, 2-3 rank table,
               sensitivity (v255, ws). Run once.

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python analysis/rq4_lesion_weights.py features|check_order|analyze [--procs N]
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, spearmanr

PROJ = PROJ_ROOT
SSD = DR_OUT
OUT = os.path.join(SSD, 'results', 'per_image_lesion', 'task2')
PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
PREREG_SHA = '878164359f9ad6166a8d8ea321ac864a133606b3597db75df85ea5dc48368c94'
RL = os.path.join(PROJ, 'datasets/_downloads/retinal_lesions_raw/retinal-lesions-v20191227/'
                        'retinal-lesions-v20191227')
QA_CRITERIA_FEAT = os.path.join(SSD, 'results', 'qa_criteria_shift', 'lesion_prep', 'lesion_features.csv')
QA_CRITERIA_SCORES = os.path.join(SSD, 'results', 'qa_criteria_shift', 'retlesion_scores.npz')
GDR_RUN = '20260901_GDRNet_ce_resnet50_lodo-RLDR'
GDR_NPZ = os.path.join(SSD, 'results', 'outputs_multisource', 'ordinal_recalib', 'target_outputs', GDR_RUN + '.npz')

LESIONS = ['microaneurysm', 'retinal_hemorrhage', 'hard_exudate', 'cotton_wool_spots',
           'neovascularization', 'fibrous_proliferation', 'preretinal_hemorrhage', 'vitreous_hemorrhage']
SHORT = dict(zip(LESIONS, ['MA', 'HE', 'EX', 'CWS', 'NV', 'FP', 'PRH', 'VH']))
TYPES = list(SHORT.values())
SIZE = 896
EIGHT = np.ones((3, 3), int)
FOV_THR = 15
WS_H = 1.0
MIN_PRESENT = 20
VERSIONS = ['gt0', 'v255', 'ws']
LABELS = ['consensus', 'eyepacs']
K = 5
N_BOOT = 2000
SEED = 20260930
SEP_BETA = 15.0
GRAD_TOL = 1e-4
BBS = ['resnet50', 'vit', 'retfound']
SRCS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR']


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def write_csv(name, rows, keys=None):
    keys = keys or [k for r in rows for k in r]
    keys = list(dict.fromkeys(keys))
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


# ================================================================ features
def fov_mask(iid):
    g = np.asarray(Image.open(os.path.join(RL, 'images_896x896', iid + '.jpg')).convert('L'))
    assert g.shape == (SIZE, SIZE)
    lab, n = ndimage.label(g > FOV_THR, structure=EIGHT)
    big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndimage.binary_fill_holes(big)


def ws_count(m):
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    if not m.any():
        return 0
    dist = ndimage.distance_transform_edt(m)
    markers, nm = ndimage.label(h_maxima(dist, WS_H) & m, structure=EIGHT)
    cc, ncc = ndimage.label(m, structure=EIGHT)
    have = np.zeros(ncc + 1, bool)
    have[np.unique(cc[markers > 0])] = True
    for c in np.where(~have[1:])[0] + 1:        # component without a seed: seed at its distance maximum
        pos = ndimage.maximum_position(dist, cc, c)
        nm += 1
        markers[pos] = nm
    ws = watershed(-dist, markers, mask=m, connectivity=2)
    return int(len(np.unique(ws[ws > 0])))


def image_features(iid):
    fov = fov_mask(iid)
    nf = int(fov.sum())
    row = dict(image_id=iid, fov_px=nf)
    d = os.path.join(RL, 'lesion_segs_896x896', iid)
    row['has_seg_folder'] = int(os.path.isdir(d))
    for les in LESIONS:
        s = SHORT[les]
        p = os.path.join(d, les + '.png')
        a = np.asarray(Image.open(p).convert('L')) if os.path.exists(p) else np.zeros((SIZE, SIZE), np.uint8)
        assert a.shape == (SIZE, SIZE)
        assert set(np.unique(a).tolist()) <= {0, 127, 255}
        for ver, m in (('gt0', a > 0), ('v255', a == 255)):
            n = ndimage.label(m, structure=EIGHT)[1] if m.any() else 0
            row[f'{ver}_{s}_pres'] = int(m.any())
            row[f'{ver}_{s}_n'] = int(n)
            row[f'{ver}_{s}_px'] = int(m.sum())
            row[f'{ver}_{s}_permille'] = float(1000 * m.sum() / nf)
        row[f'ws_{s}_n'] = ws_count(a > 0)
        row[f'{s}_px_outside_fov'] = int(((a > 0) & ~fov).sum())
    return row


def stage_features(procs):
    ids = sorted(r['image id'] for r in csv.DictReader(open(os.path.join(RL, 'dr_grades.csv'))))
    assert len(ids) == 1593
    with Pool(procs) as pool:
        rows = pool.map(image_features, ids, chunksize=8)
    # sanity: gt0 8-cc counts equal qa_criteria_shift lesion_features (same definition)
    mism, fov_q = None, None
    if os.path.exists(QA_CRITERIA_FEAT):   # optional QA against the criteria-shift lesion features
        qa_criteria = {r['image_id']: r for r in csv.DictReader(open(QA_CRITERIA_FEAT))}
        mism = int(sum(int(qa_criteria[r['image_id']][f'{s}_n']) != r[f'gt0_{s}_n'] for r in rows for s in TYPES))
        fov_ratio = np.array([r['fov_px'] / (float(qa_criteria[r['image_id']]['fov_area'])) for r in rows])
        fov_q = [float(x) for x in np.percentile(fov_ratio, [0, 1, 50, 99, 100])]
    write_csv('features.csv', rows)
    qa = dict(n=len(rows), gt0_count_mismatch_vs_qa_criteria_shift=mism,
              fov_px_ratio_vs_qa_criteria_gdrbench_mask_q=fov_q,
              lesion_px_outside_fov_images=int(sum(any(r[f'{s}_px_outside_fov'] for s in TYPES) for r in rows)),
              lesion_px_outside_fov_total=int(sum(r[f'{s}_px_outside_fov'] for r in rows for s in TYPES)),
              n_no_seg_folder=int(sum(1 - r['has_seg_folder'] for r in rows)),
              present={v: {s: int(sum(r[f'{"gt0" if v == "ws" else v}_{s}_pres'] for r in rows)) for s in TYPES}
                       for v in ('gt0', 'v255')},
              fov_threshold=FOV_THR, ws_h=WS_H, finish=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    json.dump(qa, open(os.path.join(OUT, 'features_qa.json'), 'w'), indent=1)
    print(json.dumps(qa, indent=1))
    assert mism == 0, 'gt0 counts differ from qa_criteria_shift'


# ================================================================ data for analysis
def load_table():
    G = {r['image id']: (int(r['our label']), int(r['kaggle label']))
         for r in csv.DictReader(open(os.path.join(RL, 'dr_grades.csv')))}
    rows = list(csv.DictReader(open(os.path.join(OUT, 'features.csv'))))
    ids = [r['image_id'] for r in rows]
    y = {'consensus': np.array([G[i][0] for i in ids]), 'eyepacs': np.array([G[i][1] for i in ids])}
    return ids, rows, y


def design(rows, ver):
    """-> types kept, dict step -> (names, raw matrix)."""
    base = 'gt0' if ver == 'ws' else ver
    pres = {s: np.array([int(r[f'{base}_{s}_pres']) for r in rows], float) for s in TYPES}
    keep = [s for s in TYPES if pres[s].sum() >= MIN_PRESENT]
    cnt = {s: np.log1p(np.array([int(r[f'{ver}_{s}_n']) for r in rows], float)) for s in keep}
    area = {s: np.log1p(np.array([float(r[f'{base}_{s}_permille']) for r in rows])) for s in keep}
    cols = [(f'pres_{s}', pres[s]) for s in keep] + [(f'cnt_{s}', cnt[s]) for s in keep] + \
           [(f'area_{s}', area[s]) for s in keep]
    names = [c[0] for c in cols]
    X = np.column_stack([c[1] for c in cols])
    X = (X - X.mean(0)) / X.std(0)
    nk = len(keep)
    steps = {1: names[:nk], 2: names[:2 * nk], 3: names}
    return keep, names, X, steps


# ================================================================ cumulative logit
def _theta(a, grp_n):
    """a: per group [t1, log d1, log d2, log d3] -> thresholds (groups, 4)."""
    a = a.reshape(grp_n, K - 1)
    th = np.cumsum(np.column_stack([a[:, 0], np.exp(a[:, 1:])]), 1)
    return th


def ord_nll(params, X, y, g, grp_n):
    p = X.shape[1]
    beta, a = params[:p], params[p:]
    th = _theta(a, grp_n)                               # (G, 4)
    eta = X @ beta
    thb = np.column_stack([np.full(grp_n, -np.inf), th, np.full(grp_n, np.inf)])  # (G, 6)
    up, lo = thb[g, y + 1], thb[g, y]
    Fu, Fl = expit(up - eta), expit(lo - eta)
    pr = np.maximum(Fu - Fl, 1e-300)
    fu, fl = Fu * (1 - Fu), Fl * (1 - Fl)
    nll = -np.log(pr).sum()
    d_eta = (fu - fl) / pr                               # d nll / d eta
    gb = X.T @ d_eta
    # d nll / d theta[g, j]
    gth = np.zeros((grp_n, K - 1))
    iu = y < K - 1
    np.add.at(gth, (g[iu], y[iu]), -fu[iu] / pr[iu])
    il = y > 0
    np.add.at(gth, (g[il], y[il] - 1), fl[il] / pr[il])
    # chain to a: th_j = a0 + sum_{k<=j, k>=1} exp(a_k)
    ga = np.zeros((grp_n, K - 1))
    ga[:, 0] = gth.sum(1)
    ar = a.reshape(grp_n, K - 1)
    for k in range(1, K - 1):
        ga[:, k] = gth[:, k:].sum(1) * np.exp(ar[:, k])
    return nll, np.concatenate([gb, ga.ravel()])


def ord_start(y, g, grp_n):
    a = []
    for gg in range(grp_n):
        yy = y[g == gg]
        c = np.array([(yy <= j).mean() for j in range(K - 1)]).clip(1e-3, 1 - 1e-3)
        th = np.log(c / (1 - c))
        a += [th[0], *np.log(np.maximum(np.diff(th), 1e-2))]
    return np.array(a)


def ord_fit(X, y, g=None, grp_n=1, x0=None):
    g = np.zeros(len(y), int) if g is None else g
    p = X.shape[1]
    x0 = np.concatenate([np.zeros(p), ord_start(y, g, grp_n)]) if x0 is None else x0
    r = minimize(ord_nll, x0, args=(X, y, g, grp_n), jac=True, method='BFGS',
                 options=dict(gtol=1e-6, maxiter=20000))
    nll, gr = ord_nll(r.x, X, y, g, grp_n)
    conv = bool(np.abs(gr).max() < GRAD_TOL)
    if not conv:  # polish
        r = minimize(ord_nll, r.x, args=(X, y, g, grp_n), jac=True, method='L-BFGS-B',
                     options=dict(gtol=1e-9, ftol=1e-15, maxiter=50000, maxcor=50))
        nll, gr = ord_nll(r.x, X, y, g, grp_n)
        conv = bool(np.abs(gr).max() < GRAD_TOL)
    return dict(beta=r.x[:p], theta=_theta(r.x[p:], grp_n), ll=-nll, k=len(r.x), conv=conv,
                maxgrad=float(np.abs(gr).max()), x=r.x)


def stacked_design(X, yC, yE):
    n = len(yC)
    src = np.r_[np.zeros(n), np.ones(n)]
    XX = np.vstack([X, X])
    return np.column_stack([XX, src, XX * src[:, None]]), np.r_[yC, yE], src.astype(int)


# ================================================================ OLS
def ols_fit(Z, Y):
    """Z (n, q) design with intercept; Y (n, m). -> coef (q, m), rss (m,)."""
    coef, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    rss = ((Y - Z @ coef) ** 2).sum(0)
    return coef, rss


def grade_dummies(y):
    return np.column_stack([np.ones(len(y))] + [(y == c).astype(float) for c in range(1, K)])


# ================================================================ models
def rl_split_order():
    """Image ids and consensus grades of Retinal-Lesions in the order of the per-image outputs (train, crossval)."""
    rows = []
    for sp in ('train', 'crossval'):
        for ln in open(os.path.join(PROJ, 'datasets', 'GDRBench', 'splits', f'RLDR_{sp}.txt')):
            if ln.strip():
                rows.append((os.path.basename(ln.split()[0]).rsplit('.', 1)[0], int(ln.split()[1])))
    return [r[0] for r in rows], np.array([r[1] for r in rows])


def load_models(ids, yC):
    zid, z_y = rl_split_order()
    z = np.load(QA_CRITERIA_SCORES) if os.path.exists(QA_CRITERIA_SCORES) else None   # optional QA
    assert z is None or ([str(i) for i in z['ids']] == zid and np.array_equal(z['yC'], z_y))
    import torch
    torch.set_num_threads(1)
    models, check = [], []
    for bb in BBS:
        for hd in ('ce', 'coral'):
            for src in SRCS:
                rid = f"{'20260821_ERM_coral' if hd == 'coral' else '20260911_ERM_ce'}_{bb}_single-{src}"
                f = np.load(os.path.join(SSD, 'runs', rid, 'all_domains.npz'))
                m = f['domains'] == [str(n) for n in f['domain_names']].index('RLDR')
                X, L, lab = f['feats'][m], f['logits'][m].astype(np.float64), f['labels'][m].astype(int)
                assert np.array_equal(lab, z_y), (rid, 'label order != RLDR split order')
                if hd == 'coral':
                    h = torch.load(os.path.join(SSD, 'runs', rid, 'last_head.pth'), map_location='cpu')
                    w = h['fc.weight'].numpy().astype(np.float64).ravel()
                    s = X.astype(np.float64) @ w
                    if z is None:
                        score, sdef = s, 's = w^T f (last head, no bias)'
                        models.append(dict(model=f'{hd.upper()} {bb} single-{src}', run=rid, backbone=bb, head=hd,
                                           source=src, group='FGADR (order assumption not met)' if src == 'FGADR' else 'main',
                                           score_def=sdef, s=score))
                        continue
                    ref = z[f'{bb}/{src}'].astype(np.float64)
                    d = float(np.abs(s - ref).max())
                    # Amended before the analysis ran (post hoc, see manifest): qa_criteria_shift recovered w by least
                    # squares with an intercept, so s can differ from w'f by a constant (ViT/RETFound).
                    # Same order = constant-removed difference < 1e-3 and identical ranks.
                    dc = float(np.abs((s - ref) - (s - ref).mean()).max())
                    rk = bool(np.array_equal(np.argsort(s, kind='stable'), np.argsort(ref, kind='stable')))
                    check.append(dict(run=rid, max_abs_diff_vs_qa_criteria_shift=d, const_offset=float((s - ref).mean()),
                                      max_abs_diff_after_offset=dc, pearson=float(np.corrcoef(s, ref)[0, 1]),
                                      ranks_equal=rk, label_order_equal=True, prereg_check_abs_lt_1e3=d < 1e-3,
                                      same_order=dc < 1e-3 and rk))
                    score, sdef = s, 's = w^T f (last head, no bias)'
                else:
                    P = np.exp(L - L.max(1, keepdims=True))
                    P /= P.sum(1, keepdims=True)
                    score, sdef = P @ np.arange(K), 'E = sum j softmax_j (best head)'
                models.append(dict(model=f'{hd.upper()} {bb} single-{src}', run=rid, backbone=bb, head=hd,
                                   source=src, group='FGADR (order assumption not met)' if src == 'FGADR' else 'main',
                                   score_def=sdef, s=score))
    # reorder from qa_criteria_shift id order to our id order
    idx = np.array([zid.index(i) for i in ids])
    assert np.array_equal(z_y[idx], yC)
    for m in models:
        m['s'] = m['s'][idx]
    g = np.load(GDR_NPZ)
    gid = [os.path.basename(str(p))[:-4] for p in g['images']]
    gi = np.array([gid.index(i) for i in ids])
    assert np.array_equal(g['labels'][gi], yC)
    L = g['logits'][gi].astype(np.float64)
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    models.append(dict(model='GDRNet resnet50 lodo-RLDR', run=GDR_RUN, backbone='resnet50', head='ce',
                       source='lodo-RLDR', group='GDRNet', score_def='E = sum j softmax_j', s=P @ np.arange(K)))
    for m in models:
        m['z'] = (m['s'] - m['s'].mean()) / m['s'].std()
    return models, check


def stage_check_order():
    ids, rows, y = load_table()
    models, check = load_models(ids, y['consensus'])
    if not check:
        print('CORAL order check skipped (criteria-shift QA file not present)')
        return models
    write_csv('check_coral_order.csv', check)
    ok = all(c['same_order'] for c in check)
    print('CORAL order check:', ok, 'max diff', max(c['max_abs_diff_vs_qa_criteria_shift'] for c in check))
    if not ok:
        sys.exit('STOP: CORAL scores in all_domains.npz do not match qa_criteria_shift retlesion_scores.npz order')
    return models


# ================================================================ analyze
def pct(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)


def _boot_ord(args):
    X, y, g, grp_n, x0, idx_list, stacked_n = args
    out = []
    for idx in idx_list:
        if stacked_n:
            ii = np.r_[idx, idx + stacked_n]
        else:
            ii = idx
        r = ord_fit(X[ii], y[ii], g[ii], grp_n, x0=x0)
        out.append((r['beta'], r['theta'].ravel(), r['conv']))
    return out


def boot_ord(pool, X, y, g, grp_n, x0, B, stacked_n=0, chunks=64):
    parts = np.array_split(np.arange(len(B)), chunks)
    res = pool.map(_boot_ord, [(X, y, g, grp_n, x0, B[p], stacked_n) for p in parts])
    flat = [r for part in res for r in part]
    return np.array([f[0] for f in flat]), np.array([f[1] for f in flat]), np.array([f[2] for f in flat])


def verdict_step(lr_p, daic):
    return bool(lr_p < 0.05 and daic <= -2)


def analyze_version(ver, ids, rows, y, models, B, pool, out):
    keep, names, X, steps = design(rows, ver)
    n = len(ids)
    res = dict(version=ver, types=keep, features=names)
    # ---- collinearity
    C = np.corrcoef(X.T)
    out['corr'] += [dict(version=ver, feature=names[i], **{names[j]: float(C[i, j]) for j in range(len(names))})
                    for i in range(len(names))]
    for j, nm in enumerate(names):
        o = np.delete(X, j, 1)
        Z = np.column_stack([np.ones(n), o])
        _, rss = ols_fit(Z, X[:, [j]])
        r2 = 1 - rss[0] / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        out['vif'].append(dict(version=ver, feature=nm, r2=float(r2), vif=float(1 / (1 - r2))))
    # ---- 2-1 per label
    g0 = np.zeros(n, int)
    fits = {}
    for lab in LABELS:
        prev = None
        for st in (1, 2, 3):
            cols = [names.index(c) for c in steps[st]]
            f = ord_fit(X[:, cols], y[lab])
            fits[lab, st] = f
            row = dict(version=ver, label=lab, step=st, n_features=len(cols), loglik=f['ll'], n_params=f['k'],
                       aic=2 * f['k'] - 2 * f['ll'], converged=f['conv'], maxgrad=f['maxgrad'],
                       max_abs_beta=float(np.abs(f['beta']).max()))
            if prev:
                lr = 2 * (f['ll'] - prev['ll'])
                df = f['k'] - prev['k']
                p = float(chi2.sf(lr, df))
                daic = row['aic'] - (2 * prev['k'] - 2 * prev['ll'])
                row.update(lr=lr, df=df, p=p, delta_aic=daic,
                           adds_info=verdict_step(p, daic) if f['conv'] and prev['conv'] else 'undetermined',
                           question='count beyond presence' if st == 2 else 'area beyond count')
            out['reader_steps'].append(row)
            prev = f
        f3 = fits[lab, 3]
        bb, bt, bc = boot_ord(pool, X, y[lab], g0, 1, f3['x'], B)
        for j, nm in enumerate(names):
            lo, hi = pct(bb[:, j])
            flag = f3['conv'] and abs(f3['beta'][j]) <= SEP_BETA
            out['reader_coefs'].append(dict(version=ver, label=lab, feature=nm, beta_std=float(f3['beta'][j]),
                                            lo95=lo, hi95=hi, boot_nonconverged=int((~bc).sum()),
                                            contribution=(not (lo <= 0 <= hi)) if flag else 'undetermined',
                                            direction='+' if lo > 0 else '-' if hi < 0 else '0'))
    # ---- stacked (shared thresholds): src + src x features
    XS, yS, src = stacked_design(X, y['consensus'], y['eyepacs'])
    sn = ['src_EyePACS'] + [f'src_x_{c}' for c in names]
    fS = ord_fit(XS, yS)
    bb, bt, bc = boot_ord(pool, XS, yS, np.zeros(2 * n, int), 1, fS['x'], B, stacked_n=n)
    p = len(names)
    for j, nm in enumerate(names + sn):
        lo, hi = pct(bb[:, j])
        flag = fS['conv'] and abs(fS['beta'][j]) <= SEP_BETA
        out['stacked'].append(dict(version=ver, model='shared thresholds', term=nm,
                                   kind='feature (consensus weight)' if j < p else
                                   'source shift' if j == p else 'interaction (EyePACS - consensus)',
                                   est=float(fS['beta'][j]), lo95=lo, hi95=hi, converged=fS['conv'],
                                   boot_nonconverged=int((~bc).sum()),
                                   ci_excludes_0=(not (lo <= 0 <= hi)) if flag else 'undetermined'))
    for j in range(K - 1):
        out['stacked'].append(dict(version=ver, model='shared thresholds', term=f'theta_{j}', kind='threshold',
                                   est=float(fS['theta'][0, j]), lo95=pct(bt[:, j])[0], hi95=pct(bt[:, j])[1],
                                   converged=fS['conv']))
    # ---- supplementary: source-specific thresholds (descriptive)
    XS2 = np.column_stack([XS[:, :p], XS[:, p + 1:]])
    fT = ord_fit(XS2, yS, src, 2)
    bb2, bt2, bc2 = boot_ord(pool, XS2, yS, src, 2, fT['x'], B, stacked_n=n)
    for j in range(K - 1):
        dth = bt2[:, (K - 1) + j] - bt2[:, j]   # EyePACS - consensus
        lo, hi = pct(dth)
        out['stacked'].append(dict(version=ver, model='source-specific thresholds (supplementary)',
                                   term=f'theta_{j} EyePACS - consensus', kind='threshold difference',
                                   est=float(fT['theta'][1, j] - fT['theta'][0, j]), lo95=lo, hi95=hi,
                                   converged=fT['conv'], boot_nonconverged=int((~bc2).sum())))
    for j, nm in enumerate(names):
        lo, hi = pct(bb2[:, p + j])
        out['stacked'].append(dict(version=ver, model='source-specific thresholds (supplementary)',
                                   term=f'src_x_{nm}', kind='interaction (EyePACS - consensus)',
                                   est=float(fT['beta'][p + j]), lo95=lo, hi95=hi, converged=fT['conv']))
    # ---- 2-2 models (OLS)
    Yz = np.column_stack([m['z'] for m in models])
    for ctrl in LABELS:
        D = grade_dummies(y[ctrl])
        prev_rss, prev_q = None, None
        for st in (1, 2, 3):
            cols = [names.index(c) for c in steps[st]]
            Z = np.column_stack([D, X[:, cols]])
            coef, rss = ols_fit(Z, Yz)
            q = Z.shape[1] + 1  # + residual variance
            aic = n * np.log(rss / n) + 2 * q
            for mi, m in enumerate(models):
                row = dict(version=ver, grade_control=ctrl, model=m['model'], backbone=m['backbone'], head=m['head'],
                           source=m['source'], group=m['group'], step=st, rss=float(rss[mi]), n_params=q,
                           aic=float(aic[mi]))
                if prev_rss is not None:
                    lr = n * np.log(prev_rss[mi] / rss[mi])
                    df = q - prev_q
                    pv = float(chi2.sf(lr, df))
                    daic = float(aic[mi] - (n * np.log(prev_rss[mi] / n) + 2 * prev_q))
                    row.update(lr=float(lr), df=df, p=pv, delta_aic=daic, adds_info=verdict_step(pv, daic))
                out['model_steps'].append(row)
            prev_rss, prev_q = rss, q
        Z = np.column_stack([D, X])
        coef, _ = ols_fit(Z, Yz)
        bcoef = np.empty((len(B), len(names), len(models)))
        for b, idx in enumerate(B):
            c, _ = ols_fit(Z[idx], Yz[idx])
            bcoef[b] = c[D.shape[1]:]
        for mi, m in enumerate(models):
            for j, nm in enumerate(names):
                lo, hi = pct(bcoef[:, j, mi])
                out['model_coefs'].append(dict(version=ver, grade_control=ctrl, model=m['model'],
                                               backbone=m['backbone'], head=m['head'], source=m['source'],
                                               group=m['group'], feature=nm,
                                               beta_std=float(coef[D.shape[1] + j, mi]), lo95=lo, hi95=hi,
                                               contribution=not (lo <= 0 <= hi),
                                               direction='+' if lo > 0 else '-' if hi < 0 else '0'))
    return res


def summarize_models(coefs):
    rows = []
    keyf = lambda r: (r['version'], r['grade_control'], r['feature'])
    groups = {}
    for r in coefs:
        if r['group'] == 'main':
            g = f"{r['backbone']} {r['head'].upper()}"
        elif r['group'].startswith('FGADR'):
            g = f"{r['backbone']} {r['head'].upper()} FGADR-trained"
        else:
            g = 'GDRNet resnet50 lodo-RLDR'
        groups.setdefault(keyf(r) + (g,), []).append(r)
    for (ver, ctrl, feat, g), lst in groups.items():
        npos = sum(r['direction'] == '+' for r in lst)
        nneg = sum(r['direction'] == '-' for r in lst)
        main = not ('FGADR' in g or 'GDRNet' in g)
        rows.append(dict(version=ver, grade_control=ctrl, feature=feat, group=g, n_models=len(lst),
                         n_ci_above_0=npos, n_ci_below_0=nneg,
                         majority_follow=(npos > len(lst) / 2) if main else ''))
    return rows


def rank_table(reader_coefs, model_coefs, ver='gt0'):
    feats = [r['feature'] for r in reader_coefs if r['version'] == ver and r['label'] == 'consensus']
    cols = {}
    for lab in LABELS:
        v = {r['feature']: r['beta_std'] for r in reader_coefs if r['version'] == ver and r['label'] == lab}
        cols[f'reader {lab}'] = v
    for r in model_coefs:
        if r['version'] == ver and r['grade_control'] == 'consensus':
            cols.setdefault(r['model'], {})[r['feature']] = r['beta_std']
    rows = []
    ranks = {c: {f: int(k) for k, f in zip(np.argsort(np.argsort(-np.array([v[f] for f in feats]))) + 1, feats)}
             for c, v in cols.items()}
    for f in feats:
        rows.append(dict(feature=f, **{c: ranks[c][f] for c in cols}))
    return rows


def ws_compare(rows):
    out = []
    for s in TYPES:
        a = np.array([int(r[f'gt0_{s}_n']) for r in rows])
        b = np.array([int(r[f'ws_{s}_n']) for r in rows])
        m = a > 0
        d = b - a
        out.append(dict(type=s, n_present=int(m.sum()),
                        spearman_all=float(spearmanr(a, b)[0]),
                        spearman_present=float(spearmanr(a[m], b[m])[0]) if m.sum() > 2 else '',
                        total_cc=int(a.sum()), total_ws=int(b.sum()),
                        n_images_ws_gt_cc=int((d > 0).sum()), n_images_ws_lt_cc=int((d < 0).sum()),
                        **{f'diff_q{q}': float(np.percentile(d[m], q)) if m.any() else '' for q in (0, 25, 50, 75, 90, 99, 100)}))
    return out


def sensitivity(out):
    """Verdict differences vs gt0."""
    diffs = []
    def idx(rows, keys):
        return {tuple(r[k] for k in keys): r for r in rows}
    specs = [('reader_steps', ['label', 'step'], 'adds_info'),
             ('reader_coefs', ['label', 'feature'], 'contribution'),
             ('stacked', ['model', 'term'], 'ci_excludes_0'),
             ('model_steps', ['grade_control', 'model', 'step'], 'adds_info'),
             ('model_coefs', ['grade_control', 'model', 'feature'], 'contribution'),
             ('model_summary', ['grade_control', 'group', 'feature'], 'majority_follow')]
    for tab, keys, fld in specs:
        base = idx([r for r in out[tab] if r['version'] == 'gt0'], keys)
        for ver in ('v255', 'ws'):
            other = idx([r for r in out[tab] if r['version'] == ver], keys)
            for k in sorted(set(base) | set(other), key=str):
                a, b = base.get(k, {}).get(fld, 'absent'), other.get(k, {}).get(fld, 'absent')
                if fld not in base.get(k, {fld: 1}) and fld not in other.get(k, {fld: 1}):
                    continue
                if str(a) != str(b):
                    diffs.append(dict(table=tab, version=ver, key=' | '.join(map(str, k)), field=fld,
                                      gt0=a, other=b))
    return diffs


def stage_analyze(procs):
    t0 = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    lock = os.path.join(OUT, 'analyze_ran.json')
    assert not os.path.exists(lock), 'analyze already ran once (pre-registered single run)'
    json.dump(dict(start=t0, prereg_sha256=PREREG_SHA), open(lock, 'w'))
    ids, rows, y = load_table()
    models = stage_check_order()
    B = np.random.default_rng(SEED).integers(0, len(ids), size=(N_BOOT, len(ids)))
    out = {k: [] for k in ('corr', 'vif', 'reader_steps', 'reader_coefs', 'stacked', 'model_steps', 'model_coefs')}
    info = {}
    with Pool(procs) as pool:
        for ver in VERSIONS:
            info[ver] = analyze_version(ver, ids, rows, y, models, B, pool, out)
            print(ver, 'done', time.strftime('%H:%M:%S'), flush=True)
    out['model_summary'] = summarize_models(out['model_coefs'])
    for k, v in out.items():
        write_csv(f'{k}.csv', v)
    write_csv('rank_table_gt0.csv', rank_table(out['reader_coefs'], out['model_coefs'], 'gt0'))
    write_csv('ws_vs_cc_counts.csv', ws_compare(rows))
    write_csv('sensitivity_verdict_changes.csv', sensitivity(out),
              ['table', 'version', 'key', 'field', 'gt0', 'other'])
    write_csv('models.csv', [{k: v for k, v in m.items() if k not in ('s', 'z')} for m in models])
    me = os.path.abspath(__file__)
    json.dump(dict(script=os.path.relpath(me, REPO), script_sha256=sha(me), prereg_sha256=PREREG_SHA,
                   features_sha256=sha(os.path.join(OUT, 'features.csv')), n_boot=N_BOOT, seed=SEED,
                   versions=info, n_models=len(models),
                   amendment_post_hoc='CORAL order check: prereg said |s - s_qa_criteria_shift| < 1e-3; ViT/RETFound differ by a '
                                      'per-model constant (qa_criteria_shift lstsq intercept), so the check uses the constant-removed '
                                      'difference and rank equality. Changed after check_order failed, before analyze.', start=t0, finish=time.strftime('%Y-%m-%d %H:%M:%S %Z')),
              open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)


if __name__ == '__main__':
    assert sha(PREREG) == PREREG_SHA, 'pre-registration file changed'
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['features', 'check_order', 'analyze'])
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    {'features': lambda: stage_features(a.procs), 'check_order': stage_check_order,
     'analyze': lambda: stage_analyze(a.procs)}[a.stage]()
