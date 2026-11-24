"""reference_standard task 1: consensus (C) vs EyePACS (E) grades on Retinal-Lesions, 2-rater graded response model.

P(Y_r >= k | theta) = F(a_r (theta - tau_rk)), theta ~ N(0,1), marginal ML on the 5x5 table,
F = logistic (main) / probit (sensitivity). Quadrature: 1,601-point grid on [-8, 8] with normalised N(0,1)
density weights, a in [0.05, 20] (amendment 1; the frozen prereg's Gauss-Hermite 81 was inaccurate for a >= 10).
Models: H1 (all free), H0 (tau_C = tau_E, a free), H0_k (one boundary tied), H1eq / H0eq (a_C = a_E),
profile of H1 over a_E/a_C (identification check). Image-level bootstrap 2,000.

Stages:
  run        real data (once; lock task1/ran.json)
  synthetic  simulated 2-rater data with known parameters, written to --out (scratch, discarded)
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
import time
from multiprocessing import Pool

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.special import expit, ndtr, ndtri, logit
from scipy.stats import chi2

import lib_refstd as C

K = C.K
NQ = 1601
LINKS = ['logistic', 'probit']
LA_BOUNDS = (np.log(0.05), np.log(20.0))
PAIRS16 = [(a, b) for a in (0.7, 1.5, 3, 6) for b in (0.7, 1.5, 3, 6)]
PAIRS_BOOT = [(1, 1), (3, 3), (1.5, 6), (6, 1.5)]
RATIO_GRID = np.exp(np.linspace(np.log(0.25), np.log(4), 49))
THETA = np.round(np.arange(-3, 3.0001, 0.05), 2)


def quad(n):
    """Gauss-Hermite (probabilists') nodes; used only for the quadrature check."""
    x, w = hermegauss(n)
    return x, w / w.sum()


def grid(n, L=8.0):
    x = np.linspace(-L, L, n)
    w = np.exp(-x * x / 2)
    return x, w / w.sum()


NODES, WTS = grid(NQ)


def F(link, z):
    return expit(z) if link == 'logistic' else ndtr(z)


def Finv(link, p):
    return logit(p) if link == 'logistic' else ndtri(p)


# ------------------------------------------------------------------ models: x -> (aC, aE, tauC[4], tauE[4])
def ordered(u, v):
    return u + np.concatenate([[0.0], np.cumsum(np.exp(v))])


def to_uv(t):
    d = np.maximum(np.diff(t), 1e-3)
    return t[0], np.log(d)


def tie_one(tC, k, w):
    """E thresholds with tau_Ek = tau_Ck (k = 1..4); w: log gaps, first the ones below k (k-1 .. 1), then above."""
    t = np.empty(4)
    t[k - 1] = tC[k - 1]
    below, above = w[:k - 1], w[k - 1:]
    for i, j in enumerate(range(k - 2, -1, -1)):
        t[j] = t[j + 1] - np.exp(below[i])
    for i, j in enumerate(range(k, 4)):
        t[j] = t[j - 1] + np.exp(above[i])
    return t


def tie_one_inv(tE, k):
    w = [np.log(max(tE[j + 1] - tE[j], 1e-3)) for j in range(k - 2, -1, -1)]
    w += [np.log(max(tE[j] - tE[j - 1], 1e-3)) for j in range(k, 4)]
    return np.array(w)


class Model:
    def __init__(self, name, lr=None):
        self.name, self.lr = name, lr
        self.k = int(name[3]) if name.startswith('H0_') else None
        self.n = dict(H1=10, H0=6, H1eq=9, H0eq=5, P=9).get(name, 9)

    def build(self, x):
        n = self.name
        if n == 'H1':
            return np.exp(x[0]), np.exp(x[1]), ordered(x[2], x[3:6]), ordered(x[6], x[7:10])
        if n == 'H0':
            t = ordered(x[2], x[3:6])
            return np.exp(x[0]), np.exp(x[1]), t, t
        if n == 'H1eq':
            a = np.exp(x[0])
            return a, a, ordered(x[1], x[2:5]), ordered(x[5], x[6:9])
        if n == 'H0eq':
            a, t = np.exp(x[0]), ordered(x[1], x[2:5])
            return a, a, t, t
        if n == 'P':
            return np.exp(x[0]), np.exp(x[0] + self.lr), ordered(x[1], x[2:5]), ordered(x[5], x[6:9])
        tC = ordered(x[2], x[3:6])
        return np.exp(x[0]), np.exp(x[1]), tC, tie_one(tC, self.k, x[6:9])

    def from_full(self, aC, aE, tC, tE):
        n = self.name
        uC, vC = to_uv(tC)
        uE, vE = to_uv(tE)
        tm = (tC + tE) / 2
        um, vm = to_uv(np.sort(tm))
        lam = np.log(np.sqrt(aC * aE))
        if n == 'H1':
            return np.r_[np.log(aC), np.log(aE), uC, vC, uE, vE]
        if n == 'H0':
            return np.r_[np.log(aC), np.log(aE), um, vm]
        if n == 'H1eq':
            return np.r_[lam, uC, vC, uE, vE]
        if n == 'H0eq':
            return np.r_[lam, um, vm]
        if n == 'P':
            return np.r_[np.log(aC), uC, vC, uE, vE]
        return np.r_[np.log(aC), np.log(aE), uC, vC, tie_one_inv(tE, self.k)]

    def bounds(self):
        n = self.name
        if n in ('H1eq', 'H0eq', 'P'):
            na = 1
        else:
            na = 2
        return [LA_BOUNDS] * na + [(-40.0, 40.0)] * (self.n - na)


MODELS = ['H1', 'H0', 'H0_1', 'H0_2', 'H0_3', 'H0_4', 'H1eq', 'H0eq']


def cat_probs(link, a, t, nodes):
    cum = F(link, a * (nodes[:, None] - t[None, :]))
    one = np.ones((len(nodes), 1))
    zero = np.zeros((len(nodes), 1))
    c = np.hstack([one, cum, zero])
    return c[:, :-1] - c[:, 1:]


def cell_probs(link, aC, aE, tC, tE, nodes=NODES, wts=WTS):
    PC, PE = cat_probs(link, aC, tC, nodes), cat_probs(link, aE, tE, nodes)
    return (PC * wts[:, None]).T @ PE


def loglik_full(link, tab, aC, aE, tC, tE, nodes=NODES, wts=WTS):
    P = cell_probs(link, aC, aE, tC, tE, nodes, wts)
    return float((tab * np.log(np.maximum(P, 1e-300))).sum())


def nll(x, model, link, tab):
    return -loglik_full(link, tab, *model.build(x))


def start_full(link, tab, aC, aE):
    out = []
    for marg, a in ((tab.sum(1), aC), (tab.sum(0), aE)):
        q = np.clip(np.cumsum(marg[::-1])[::-1][1:] / marg.sum(), 1e-3, 1 - 1e-3)  # P(Y >= k), k = 1..4
        t = -Finv(link, q) * np.sqrt(1 + a * a) / a
        out.append(np.maximum.accumulate(t + np.arange(4) * 1e-3))
    return aC, aE, out[0], out[1]


def fit(model, link, tab, starts_x):
    best, n_best, res_all = None, 0, []
    for x0 in starts_x:
        r = minimize(nll, x0, args=(model, link, tab), method='L-BFGS-B', bounds=model.bounds(),
                     options=dict(maxiter=5000, maxfun=50000, ftol=1e-13, gtol=1e-8))
        res_all.append(r.fun)
        if best is None or r.fun < best.fun - 1e-9:
            best = r
    n_best = int(sum(f <= best.fun + 1e-4 for f in res_all))
    nm = minimize(nll, best.x, args=(model, link, tab), method='Nelder-Mead',
                  options=dict(maxiter=4000 * model.n, xatol=1e-9, fatol=1e-11))
    polished = False
    lo = np.array([b[0] for b in model.bounds()])
    hi = np.array([b[1] for b in model.bounds()])
    if nm.fun < best.fun - 1e-9 and np.all(nm.x >= lo) and np.all(nm.x <= hi):
        x, f, polished = nm.x, nm.fun, True
    else:
        x, f = best.x, best.fun
    aC, aE, tC, tE = model.build(x)
    at_bound = bool(np.any(np.abs(np.log([aC, aE])[:, None] - np.array(LA_BOUNDS)[None, :]) < 1e-3))
    return dict(x=x, ll=-f, aC=aC, aE=aE, tC=tC, tE=tE, at_bound=at_bound, n_best=n_best,
                n_starts=len(starts_x), polished=polished, conv=bool(best.success))


def full_fit_all(link, tab, prev=None, pairs=PAIRS16):
    """Fit every model. prev: dict model -> fit of the full data (bootstrap: extra start)."""
    out = {}
    for name in MODELS:
        m = Model(name)
        starts = [m.from_full(*start_full(link, tab, a, b)) for a, b in pairs]
        if prev is not None:
            p = prev[name]
            starts = [m.from_full(p['aC'], p['aE'], p['tC'], p['tE'])] + starts
        out[name] = fit(m, link, tab, starts)
    return out


def profile(link, tab, h1):
    rows = []
    for r in RATIO_GRID:
        m = Model('P', lr=np.log(r))
        a0 = np.sqrt(h1['aC'] * h1['aE'] / r)
        starts = [m.from_full(a0, a0 * r, h1['tC'], h1['tE'])]
        starts += [m.from_full(*start_full(link, tab, a, a * r)) for a in (0.7, 1.5, 3, 6)]
        f = fit(m, link, tab, starts)
        rows.append(dict(ratio=r, ll=f['ll'], aC=f['aC'], aE=f['aE'], tC=f['tC'], tE=f['tE'], at_bound=f['at_bound']))
    return rows


def expected_curve(link, a, t):
    return F(link, a * (THETA[:, None] - t[None, :])).sum(1)


# ------------------------------------------------------------------ descriptive
def kappa_w(tab, kind):
    n = tab.sum()
    i, j = np.meshgrid(np.arange(K), np.arange(K), indexing='ij')
    w = np.abs(i - j) / (K - 1) if kind == 'linear' else ((i - j) / (K - 1)) ** 2
    O = tab / n
    E = np.outer(tab.sum(1), tab.sum(0)) / n ** 2
    return 1 - (w * O).sum() / (w * E).sum()


def describe(tab):
    n = tab.sum()
    return dict(n=int(n), agree=np.trace(tab) / n, kappa_linear=kappa_w(tab, 'linear'),
                kappa_quadratic=kappa_w(tab, 'quadratic'),
                n_E_gt_C=int(np.triu(tab, 1).sum()), n_E_lt_C=int(np.tril(tab, -1).sum()))


def table(c, e):
    return np.bincount(c * K + e, minlength=K * K).reshape(K, K).astype(float)


# ------------------------------------------------------------------ bootstrap worker
G = {}


def _init(prev):
    G['prev'] = prev


def boot_one(args):
    b, tab = args
    out = {}
    for link in LINKS:
        fits = full_fit_all(link, tab, prev=G['prev'][link], pairs=PAIRS_BOOT)
        out[link] = {m: np.r_[f['aC'], f['aE'], f['tC'], f['tE'], f['ll'], f['at_bound']] for m, f in fits.items()}
    return b, out


# ------------------------------------------------------------------ girth comparison
def girth_check(link, tab, c, e, h1, girth_dir):
    if link != 'logistic':
        return None
    sys.path.insert(0, girth_dir)
    import girth
    res = girth.grm_mml(np.vstack([c, e]).astype(int))
    a = np.asarray(res['Discrimination'], float)
    d = np.asarray(res['Difficulty'], float)
    ll_g = loglik_full('logistic', tab, a[0], a[1], d[0], d[1])
    ll_g_flip = loglik_full('logistic', tab, a[0], a[1], -d[0][::-1], -d[1][::-1])
    diff = h1['ll'] - ll_g
    if h1['ll'] < ll_g - 0.01:
        verdict = 'ours_failed'
    elif diff <= 0.5:
        verdict = 'agree'
    else:
        verdict = 'girth_not_converged_or_bounded'
    return dict(girth_version=getattr(girth, '__version__', '0.8.0'), girth_a=a.tolist(), girth_tau=d.tolist(),
                ll_ours=h1['ll'], ll_girth_params=ll_g, ll_girth_params_sign_flipped=ll_g_flip,
                ours_minus_girth=diff, verdict=verdict,
                ours_a=[h1['aC'], h1['aE']], ours_tau=[h1['tC'].tolist(), h1['tE'].tolist()])


# ------------------------------------------------------------------ main analysis
def pct(v, axis=0):
    v = np.asarray(v, float)
    return np.nanpercentile(v, 2.5, axis=axis), np.nanpercentile(v, 97.5, axis=axis)


def analyse(c, e, out, rng, n_boot, procs, girth_dir, real):
    t0 = C.now()
    tab = table(c, e)
    np.savetxt(os.path.join(out, 'table_CxE.csv'), tab, fmt='%d', delimiter=',',
               header='rows = C (consensus) grade 0..4, cols = E (EyePACS) grade 0..4', comments='# ')

    # bootstrap index draws (image level), shared by all quantities
    n = len(c)
    idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    btabs = [table(c[i], e[i]) for i in idx]

    # 1-1 descriptive
    d = describe(tab)
    bd = [describe(t) for t in btabs]
    rows = []
    for key in ('agree', 'kappa_linear', 'kappa_quadratic', 'n_E_gt_C', 'n_E_lt_C'):
        lo, hi = pct([x[key] for x in bd])
        rows.append([key, d[key], lo, hi])
    C.write_csv(os.path.join(out, 'agreement.csv'), ['quantity', 'point', 'lo95', 'hi95'], rows)

    # 1-2 full-data fits
    fits = {link: full_fit_all(link, tab) for link in LINKS}
    qcheck = {}
    for link in LINKS:
        h1 = fits[link]['H1']
        qcheck[link] = {'gauss_hermite_81': loglik_full(link, tab, h1['aC'], h1['aE'], h1['tC'], h1['tE'], *quad(81)) - h1['ll'],
                        'grid_3201': loglik_full(link, tab, h1['aC'], h1['aE'], h1['tC'], h1['tE'], *grid(3201)) - h1['ll']}
    json.dump(qcheck, open(os.path.join(out, 'quadrature_check.json'), 'w'), indent=1)
    frows = []
    for link in LINKS:
        for m in MODELS:
            f = fits[link][m]
            frows.append([link, m, Model(m).n, f['ll'], 2 * Model(m).n - 2 * f['ll'], f['aC'], f['aE'],
                          *f['tC'], *f['tE'], f['at_bound'], f['n_best'], f['n_starts'], f['polished'], f['conv']])
    C.write_csv(os.path.join(out, 'fits.csv'),
                ['link', 'model', 'n_par', 'loglik', 'AIC', 'a_C', 'a_E'] + [f'tau_C{k}' for k in range(1, 5)]
                + [f'tau_E{k}' for k in range(1, 5)] + ['a_at_bound', 'n_starts_at_best', 'n_starts', 'nm_polished',
                                                         'lbfgs_converged'], frows)

    # profile (identification check)
    prof = {link: profile(link, tab, fits[link]['H1']) for link in LINKS}
    prow = []
    ident = {}
    for link in LINKS:
        llmax = max(max(r['ll'] for r in prof[link]), fits[link]['H1']['ll'])
        inside = [r['ratio'] for r in prof[link] if r['ll'] >= llmax - 1.92]
        weak = (len(inside) == 0 or np.isclose(min(inside), RATIO_GRID[0]) or np.isclose(max(inside), RATIO_GRID[-1]))
        dts = np.array([r['tE'] - r['tC'] for r in prof[link] if r['ll'] >= llmax - 1.92])
        ident[link] = dict(llmax=llmax, ratio_in_95=[min(inside), max(inside)] if inside else None,
                           weak=bool(weak), drop_at_ends=[llmax - prof[link][0]['ll'], llmax - prof[link][-1]['ll']],
                           dtau_range_in_95=[dts.min(0).tolist(), dts.max(0).tolist()] if len(dts) else None)
        for r in prof[link]:
            prow.append([link, r['ratio'], r['ll'], llmax - r['ll'], r['aC'], r['aE'], *(r['tE'] - r['tC']), r['at_bound']])
    C.write_csv(os.path.join(out, 'profile_ratio.csv'),
                ['link', 'ratio_aE_over_aC', 'loglik', 'drop_from_max', 'a_C', 'a_E'] +
                [f'dtau{k}' for k in range(1, 5)] + ['a_at_bound'], prow)
    json.dump(ident, open(os.path.join(out, 'identification.json'), 'w'), indent=1)

    # girth comparison (once, real data H1 logistic)
    gc = girth_check('logistic', tab, c, e, fits['logistic']['H1'], girth_dir) if girth_dir else None
    json.dump(gc, open(os.path.join(out, 'girth_check.json'), 'w'), indent=1, default=float)
    if gc is not None and gc['verdict'] == 'ours_failed':
        raise SystemExit('optimisation worse than girth; stop and report')

    # bootstrap
    t1 = time.time()
    prev = {link: {m: dict(aC=f['aC'], aE=f['aE'], tC=f['tC'], tE=f['tE']) for m, f in fits[link].items()}
            for link in LINKS}
    res = [None] * n_boot
    with Pool(procs, initializer=_init, initargs=(prev,)) as pool:
        for b, r in pool.imap_unordered(boot_one, list(enumerate(btabs)), chunksize=4):
            res[b] = r
    boot = {link: {m: np.stack([res[b][link][m] for b in range(n_boot)]) for m in MODELS} for link in LINKS}
    np.savez_compressed(os.path.join(out, 'boot_params.npz'),
                        **{f'{link}__{m}': boot[link][m] for link in LINKS for m in MODELS},
                        columns=np.array(['a_C', 'a_E'] + [f'tau_C{k}' for k in range(1, 5)] +
                                         [f'tau_E{k}' for k in range(1, 5)] + ['loglik', 'a_at_bound']))
    boot_sec = time.time() - t1

    # tests and verdicts
    trows, verdict_rows = [], []
    for link in LINKS:
        f = fits[link]
        for test, alt, null, df in [('H0_vs_H1', 'H1', 'H0', 4), ('H0_vs_H1_df3', 'H1', 'H0', 3)] + \
                [(f'H0_{k}_vs_H1', 'H1', f'H0_{k}', 1) for k in range(1, 5)] + [('H0eq_vs_H1eq', 'H1eq', 'H0eq', 4)]:
            lr = max(2 * (f[alt]['ll'] - f[null]['ll']), 0.0)
            p = chi2.sf(lr, df)
            daic = (2 * Model(null).n - 2 * f[null]['ll']) - (2 * Model(alt).n - 2 * f[alt]['ll'])
            if null in ('H0', 'H0eq'):
                v = 'differ' if (p < 0.05 and daic >= 2) else 'not_shown'
            else:
                v = 'differ' if p < 0.05 else 'not_shown'
            trows.append([link, test, null, alt, lr, df, p, daic, v])
    C.write_csv(os.path.join(out, 'tests.csv'),
                ['link', 'test', 'null', 'alt', 'LR', 'df', 'p', 'AIC_null_minus_alt', 'verdict'], trows)

    drows = []
    for link in LINKS:
        for m in ('H1', 'H1eq'):
            f, bt = fits[link][m], boot[link][m]
            for k in range(4):
                pt = f['tE'][k] - f['tC'][k]
                bv = bt[:, 6 + k] - bt[:, 2 + k]
                lo, hi = pct(bv)
                v = 'differ' if (lo > 0 or hi < 0) else 'not_shown'
                cond = ident[link]['weak'] and m == 'H1'
                drows.append([link, m, k + 1, pt, lo, hi, int(np.isnan(bv).sum()), v,
                              'conditional_weak_identification' if cond else ''])
            if m == 'H1':
                r = bt[:, 1] / bt[:, 0]
                lo, hi = pct(r)
                drows.append([link, m, 'aE_over_aC', f['aE'] / f['aC'], lo, hi, 0, '',
                              'conditional_weak_identification' if ident[link]['weak'] else ''])
            bnd = bt[:, -1].sum()
            drows.append([link, m, 'n_boot_a_at_bound', bnd, '', '', '', '', ''])
    C.write_csv(os.path.join(out, 'delta_tau.csv'),
                ['link', 'model', 'k', 'point', 'lo95', 'hi95', 'n_nan', 'verdict', 'flag'], drows)

    # expected-grade curves (H1)
    crows = []
    for link in LINKS:
        f, bt = fits[link]['H1'], boot[link]['H1']
        ec, ee = expected_curve(link, f['aC'], f['tC']), expected_curve(link, f['aE'], f['tE'])
        bc = np.stack([expected_curve(link, r[0], r[2:6]) for r in bt])
        be = np.stack([expected_curve(link, r[1], r[6:10]) for r in bt])
        lc, hc = pct(bc)
        le, he = pct(be)
        ld, hd = pct(be - bc)
        for i, th in enumerate(THETA):
            crows.append([link, th, ec[i], lc[i], hc[i], ee[i], le[i], he[i], ee[i] - ec[i], ld[i], hd[i]])
    C.write_csv(os.path.join(out, 'curves.csv'),
                ['link', 'theta', 'EY_C', 'EY_C_lo95', 'EY_C_hi95', 'EY_E', 'EY_E_lo95', 'EY_E_hi95',
                 'diff_E_minus_C', 'diff_lo95', 'diff_hi95'], crows)

    C.manifest(out, t0, dict(n_boot=n_boot, seed=[C.SEED, 1] if real else 'synthetic', quadrature=f'grid {NQ} on [-8,8]',
                             boot_seconds=boot_sec, identification=ident, n_images=int(n)))
    return fits, ident, trows, drows


def simulate(rng, n, link, aC, aE, tC, tE):
    th = rng.standard_normal(n)
    def draw(a, t):
        cum = F(link, a * (th[:, None] - t[None, :]))
        u = rng.random(n)
        return (u[:, None] < cum).sum(1)
    return draw(aC, tC), draw(aE, tE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--procs', type=int, default=36)
    ap.add_argument('--n_boot', type=int, default=C.N_BOOT)
    ap.add_argument('--girth_dir', default=None, help='unpacked girth 0.8.0 wheel (scratch)')
    a = ap.parse_args()
    C.check_env()
    C.check_prereg()
    if a.stage == 'run':
        out = os.path.join(C.OUT, 'task1')
        assert a.out is None and a.n_boot == C.N_BOOT
        C.lock(out, True)
        _, c, e = C.rldr_grades()
        analyse(c, e, out, np.random.default_rng([C.SEED, 1]), a.n_boot, a.procs, a.girth_dir, True)
    else:
        assert a.out and not a.out.startswith(C.OUT)
        os.makedirs(a.out, exist_ok=True)
        rng = np.random.default_rng(12345)
        # rater E shifted on boundaries 2-3, different discrimination
        c, e = simulate(rng, 1593, 'logistic', 2.0, 3.0, np.array([-0.3, 0.6, 1.4, 2.0]),
                        np.array([-0.3, 0.9, 1.9, 2.1]))
        json.dump(dict(truth=dict(aC=2.0, aE=3.0, tC=[-0.3, 0.6, 1.4, 2.0], tE=[-0.3, 0.9, 1.9, 2.1])),
                  open(os.path.join(a.out, 'truth.json'), 'w'))
        analyse(c, e, a.out, np.random.default_rng(1), a.n_boot, a.procs, a.girth_dir, False)
    print('done', C.now())


if __name__ == '__main__':
    main()
