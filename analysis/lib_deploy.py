"""deploy_lesion shared helpers: pre-registration / lock checks, job list from the per_image_lesion config, per_image_lesion bootstrap
weights, weighted rank statistics and a replicate-vectorised weighted cumulative-logit fit.

Nothing here reads results; the stage scripts do.
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.special import expit

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = PROJ_ROOT
import rq1_recal_per_image as R   # noqa: E402  (unchanged; imports the recal_benchmark modules unchanged)

B = R.B
SSD = DR_OUT
OUT = os.path.join(SSD, 'results', 'deploy_lesion')
PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
PREREG_SHA = '4850d3cd04dc290219bcedc335aef7e4b0ae177758a656f45d3d1ce2646ea4c2'
per_image_lesion = os.path.join(SSD, 'results', 'per_image_lesion')
PER_IMAGE = os.path.join(per_image_lesion, 'task1', 'per_image')
CFG_DEFAULT = R.DEFAULT_CFG
K = 5
N_BOOT = R.N_BOOT
LABELS = ['k1', 'k5', 'k10', 'k20', 'half']


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S %Z')


def check_prereg():
    assert sha(PREREG) == PREREG_SHA, 'pre-registration file changed'


def take_lock(folder, name='ran.json', synthetic=False):
    """Single-run lock (skipped for synthetic test runs, which write to a scratch folder)."""
    os.makedirs(folder, exist_ok=True)
    if synthetic:
        return
    p = os.path.join(folder, name)
    assert not os.path.exists(p), f'{p} exists: this stage already ran once (pre-registered single run)'
    json.dump(dict(start=now(), prereg_sha256=PREREG_SHA), open(p, 'w'))


def write_csv(path, rows, keys=None):
    keys = list(dict.fromkeys(keys or [k for r in rows for k in r]))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def jobs_from_config(cfg_path):
    cfg = json.loads(open(cfg_path).read().replace('$DR_OUT', DR_OUT))
    return cfg, R.expand(cfg)


def jkey(job):
    return '__'.join(job)


def cell_of(job):
    return tuple(job[:3])


def pct(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)


def boot_weights(meta):
    """per_image_lesion weights (row 0 = all ones = point estimate)."""
    Wb = R.boot_weights(meta['n'], meta['set_code'], meta['dom_idx'])
    return np.vstack([np.ones((1, meta['n'])), Wb])


def lsets(meta):
    return [(a, int(b)) for a, b in (s.split(':') for s in meta['lsets'])]


def labelled_items(z, rep, lab, dr):
    if lab == 'half':
        return z['idx_cal'][rep]
    it = z[f'shots_{lab}'][rep, dr]
    return it[it >= 0]


# ------------------------------------------------------------------ weighted rank statistics
def _groups(s):
    order = np.argsort(s, kind='stable')
    ss = s[order]
    starts = np.r_[0, np.where(np.diff(ss) != 0)[0] + 1]
    return order, starts


def wauc(s, pos, W):
    """AUC of score s for binary pos under weight rows W (R, n); ties count 1/2. -> (R,)"""
    order, starts = _groups(s)
    p = pos[order].astype(float)
    Wo = W[:, order]
    Wp = np.add.reduceat(Wo * p, starts, axis=1)
    Wn = np.add.reduceat(Wo * (1 - p), starts, axis=1)
    below = np.cumsum(Wn, 1) - Wn
    U = (Wp * (below + 0.5 * Wn)).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return U / (Wp.sum(1) * Wn.sum(1))


def _wranks(s, W):
    order, starts = _groups(s)
    Wo = W[:, order]
    Wg = np.add.reduceat(Wo, starts, axis=1)
    rg = np.cumsum(Wg, 1) - Wg + (Wg + 1) / 2
    gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(s)]))
    r = np.empty_like(Wo)
    r[:, order] = rg[:, gid]
    return r


def wspearman(s, y, W):
    """Spearman rho of the multiset where image i appears W[r, i] times. -> (R,)"""
    rs, ry = _wranks(s, W), _wranks(y.astype(float), W)
    sw = W.sum(1, keepdims=True)
    ms, my = (W * rs).sum(1, keepdims=True) / sw, (W * ry).sum(1, keepdims=True) / sw
    cs, cy = rs - ms, ry - my
    with np.errstate(invalid='ignore', divide='ignore'):
        return (W * cs * cy).sum(1) / np.sqrt((W * cs ** 2).sum(1) * (W * cy ** 2).sum(1))


def wbacc_counts(y, p):
    """Indicator columns for 5-grade bAcc: (y==c & p==c) c=0..4, (y==c) c=0..4."""
    return np.column_stack([(y == c) & (p == c) for c in range(K)] + [y == c for c in range(K)]).astype(float)


def bacc_from(Rm):
    with np.errstate(invalid='ignore', divide='ignore'):
        rec = np.where(Rm[..., K:2 * K] > 0, Rm[..., :K] / Rm[..., K:2 * K], np.nan)
    return np.nanmean(rec, -1)


# ------------------------------------------------------------------ weighted cumulative logit, one covariate
GTOL = 1e-6


def _ord_fit_cats(x, c, C, W, x0=None, max_iter=100):
    """Categories c in 0..C-1 (all present with positive weight in every row of W).
    P(Y<=j) = expit(theta_j - beta x). Newton with step halving, vectorised over rows of W.
    -> params (R, 1 + C-1) [beta, theta...], converged (R,)"""
    n, Rr, P = len(x), W.shape[0], C
    DA = np.zeros((n, P))
    DB = np.zeros((n, P))
    DA[:, 0] = -x
    DB[:, 0] = -x
    top, bot = c == C - 1, c == 0
    DA[~top, 1 + c[~top]] = 1
    DB[~bot, c[~bot]] = 1                     # lower threshold index c-1 -> column 1 + c - 1
    DA[top] = 0
    DB[bot] = 0
    AA = (DA[:, :, None] * DA[:, None, :]).reshape(n, P * P)
    BB = (DB[:, :, None] * DB[:, None, :]).reshape(n, P * P)
    AB = (DA[:, :, None] * DB[:, None, :] + DB[:, :, None] * DA[:, None, :]).reshape(n, P * P)

    def parts(th):
        beta, t = th[:, :1], th[:, 1:]
        tb = np.concatenate([np.full((Rr, 1), -np.inf), t, np.full((Rr, 1), np.inf)], 1)
        up = np.take_along_axis(tb, np.broadcast_to(c + 1, (Rr, n)), 1) - beta * x
        lo = np.take_along_axis(tb, np.broadcast_to(c, (Rr, n)), 1) - beta * x
        Fu, Fl = expit(up), expit(lo)
        pr = Fu - Fl
        ok = (np.diff(t, axis=1) > 0).all(1) & (pr > 0).all(1)
        return up, lo, Fu, Fl, np.where(pr > 0, pr, 1e-300), ok

    def loglik(th):
        *_, pr, ok = parts(th)
        ll = (W * np.log(pr)).sum(1)
        return np.where(ok, ll, -np.inf)

    if x0 is None:
        cum = np.array([[(W[r] * (c <= j)).sum() / W[r].sum() for j in range(C - 1)] for r in range(Rr)])
        cum = cum.clip(1e-4, 1 - 1e-4)
        th = np.column_stack([np.zeros(Rr), np.log(cum / (1 - cum))])
    else:
        th = np.array(x0, float).copy()
    ll = loglik(th)
    conv = np.zeros(Rr, bool)
    for _ in range(max_iter):
        up, lo, Fu, Fl, pr, ok = parts(th)
        fu, fl = Fu * (1 - Fu), Fl * (1 - Fl)
        ga, gb = fu / pr, -fl / pr
        dfu, dfl = fu * (1 - 2 * Fu), fl * (1 - 2 * Fl)
        haa = dfu / pr - ga ** 2
        hbb = -dfl / pr - gb ** 2
        hab = fu * fl / pr ** 2
        g = (W * ga) @ DA + (W * gb) @ DB
        H = ((W * haa) @ AA + (W * hbb) @ BB + (W * hab) @ AB).reshape(Rr, P, P)
        gmax = np.abs(g).max(1)
        conv = gmax < GTOL
        if conv.all():
            break
        act = ~conv
        try:
            step = np.linalg.solve(H[act], -g[act][:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            step = np.stack([np.linalg.lstsq(h, -gg, rcond=None)[0] for h, gg in zip(H[act], g[act])])
        th_a, ll_a = th[act], ll[act]
        lam = np.ones(len(th_a))
        acc = np.zeros(len(th_a), bool)
        new = th_a.copy()
        new_ll = ll_a.copy()
        for _h in range(40):
            cand = th_a + lam[:, None] * step
            todo = ~acc
            if not todo.any():
                break
            Wsub = W[act][todo]
            cl = _ll_rows(cand[todo], x, c, C, Wsub)
            good = cl >= ll_a[todo] - 1e-10
            idx = np.where(todo)[0]
            new[idx[good]] = cand[todo][good]
            new_ll[idx[good]] = cl[good]
            acc[idx[good]] = True
            lam[idx[~good]] /= 2
        th[act], ll[act] = new, new_ll
        if not acc.any():
            break
    up, lo, Fu, Fl, pr, ok = parts(th)
    fu, fl = Fu * (1 - Fu), Fl * (1 - Fl)
    g = (W * (fu / pr)) @ DA + (W * (-fl / pr)) @ DB
    conv = (np.abs(g).max(1) < GTOL) & ok
    return th, conv


def _ll_rows(th, x, c, C, W):
    Rr = len(th)
    beta, t = th[:, :1], th[:, 1:]
    tb = np.concatenate([np.full((Rr, 1), -np.inf), t, np.full((Rr, 1), np.inf)], 1)
    up = np.take_along_axis(tb, np.broadcast_to(c + 1, (Rr, len(x))), 1) - beta * x
    lo = np.take_along_axis(tb, np.broadcast_to(c, (Rr, len(x))), 1) - beta * x
    pr = expit(up) - expit(lo)
    ok = (np.diff(t, axis=1) > 0).all(1) & (pr > 0).all(1)
    ll = (W * np.log(np.where(pr > 0, pr, 1e-300))).sum(1)
    return np.where(ok, ll, -np.inf)


def ord_positions(x, y, W, x0=None):
    """Weighted fits of grade y (0..4) ~ x for each row of W. Grades with zero weight in a row are
    dropped for that row (constrained MLE: neighbouring thresholds coincide).
    -> pos (R, 4) boundary positions theta_{k-1}/beta for boundary k-1|k (inf if an extreme grade is
       absent), beta (R,), conv (R,), params {pattern tuple: (params, rows)}. x0 = {pattern: params (P,)}
    gives starting values (bootstrap: the point estimate) for rows with that category pattern."""
    Rr = W.shape[0]
    pos = np.full((Rr, K - 1), np.nan)
    beta = np.full(Rr, np.nan)
    conv = np.zeros(Rr, bool)
    params = {}
    tot = np.column_stack([(W * (y == g)).sum(1) for g in range(K)])      # (R, 5)
    pats = tot > 0
    upat, inv = np.unique(pats, axis=0, return_inverse=True)
    inv = inv.ravel()
    for pi, pat in enumerate(upat):
        rows = np.where(inv == pi)[0]
        present = np.where(pat)[0]
        C = len(present)
        if C < 2:
            continue
        keep = np.isin(y, present)
        cmap = np.full(K, -1)
        cmap[present] = np.arange(C)
        cc = cmap[y[keep]]
        st = None
        if x0 is not None and tuple(pat) in x0:
            st = np.tile(x0[tuple(pat)], (len(rows), 1))
        th, cv = _ord_fit_cats(x[keep], cc, C, W[rows][:, keep], x0=st)
        params[tuple(pat)] = th
        bt, t = th[:, 0], th[:, 1:]
        # boundary k-1|k (k=1..4): threshold between the highest present grade < k and lowest present >= k
        for k in range(1, K):
            below = present[present < k]
            above = present[present >= k]
            if len(below) == 0:
                pos[rows, k - 1] = -np.inf
                continue
            if len(above) == 0:
                pos[rows, k - 1] = np.inf
                continue
            j = cmap[below[-1]]            # threshold index between category j and j+1
            pos[rows, k - 1] = t[:, j] / bt
        beta[rows] = bt
        conv[rows] = cv
    return pos, beta, conv, params


def estimable(y_eval, beta_pt, conv_pt, min_n=5):
    """Pre-registered rule on the point sample: grade with < min_n images -> its two adjacent
    boundaries not estimable; beta <= 0 or non-converged -> none estimable. -> bool (4,)"""
    n = np.bincount(y_eval, minlength=K)
    ok = np.ones(K - 1, bool)
    for g in range(K):
        if n[g] < min_n:
            if g >= 1:
                ok[g - 1] = False
            if g <= K - 2:
                ok[g] = False
    if not (conv_pt and beta_pt > 0):
        ok[:] = False
    return ok
