"""Does the 6-domain GDRNet need a different grade boundary per institution?

Pre-registered in $DR_OUT/results/outputs_pooled/per_domain_boundary/
README_prereg_frozen.md (sha256 checked below). CPU only; the model outputs come
from prep_per_domain_boundary_outputs.py (last = epoch-100 weights).

Score E = sum_j j * softmax_j. Four cuts on E, grade = #(E > c_k).
  C0 argmax | C1 one common set of cuts (equal-weight mean of 6 domain bAccs)
  C2 per-domain cuts | C3 per-domain CE bias-only (reference)
Part 1 train fit, Part 2 train->crossval (main verdict), Part 3 crossval
half/half cross-fit x20, Part 4 cut positions (bootstrap CIs) + order quality.

Usage:
  python analysis/lib_site_boundary.py
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

PROJ = PROJ_ROOT
import lib_recal_ordinal as FC  # noqa: E402  (midpoint / oracle / predict: reused unchanged)
import lib_recal_ce as FCE    # noqa: E402  (bias-only: reused unchanged)

OUT = DR_OUT + '/results/outputs_pooled/per_domain_boundary'
NPZ = os.path.join(OUT, 'outputs', 'last_outputs.npz')
PREREG_SHA = 'bdf975e50f7085bc13b8fbc03a016ecc279ab3fc86da1daf1113221271d64c2a'
DOMS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
DOMS5 = [d for d in DOMS if d != 'IDRID']
BEST_CV_ARGMAX = dict(APTOS=.647, DEEPDR=.680, FGADR=.619, IDRID=.516, MESSIDOR=.574, RLDR=.458)
K = 5
SEED = 20260929
N_BOOT = 1000
N_SPLIT = 20
MEMO_THR = 0.95

warnings.filterwarnings('ignore', message='y_pred contains classes not in y_true')


def bacc(y, p):
    return float(balanced_accuracy_score(y, p))


# ---------------------------------------------------------------- cut search
def _bacc_rows(pred, y):
    """bAcc of every row of pred (m x n) against y, as sklearn computes it."""
    rec = [(pred[:, y == c] == c).sum(1) / (y == c).sum() for c in range(K) if (y == c).any()]
    return np.mean(np.stack(rec, 1), axis=1)


def _search(E, objective, cands, init):
    """FC.oracle_boundaries' coordinate search with a vectorised objective."""
    bounds = list(init)
    for _ in range(3):
        for bi in range(K - 1):
            others = sum((E > bounds[j]).astype(np.int64) for j in range(K - 1) if j != bi)
            pred = others[None, :] + (E[None, :] > cands[:, None])
            score = objective(pred)
            ok = np.ones(len(cands), bool)
            if bi > 0:
                ok &= cands > bounds[bi - 1]
            if bi < K - 2:
                ok &= cands < bounds[bi + 1]
            if ok.any():
                score = np.where(ok, score, -np.inf)
                bounds[bi] = cands[int(np.argmax(score))]
    return bounds


def fit_c2(E, y):
    cands = np.linspace(E.min(), E.max(), 200)
    return _search(E, lambda P: _bacc_rows(P, y), cands, FC.estimate_boundaries_midpoint(E, y))


def fit_c1(Es, ys):
    """Common cuts: maximise the equal-weight mean of the per-domain bAccs."""
    E, y = np.concatenate(Es), np.concatenate(ys)
    edges = np.cumsum([0] + [len(e) for e in Es])
    cands = np.linspace(E.min(), E.max(), 200)

    def obj(P):
        return np.mean(np.stack([_bacc_rows(P[:, a:b], y[a:b])
                                 for a, b in zip(edges[:-1], edges[1:])], 1), axis=1)
    return _search(E, obj, cands, FC.estimate_boundaries_midpoint(E, y))


def fit_c1_slow(Es, ys):
    """Loop reference for fit_c1 (sklearn per candidate), used once as a check."""
    E, y = np.concatenate(Es), np.concatenate(ys)
    cands = np.linspace(E.min(), E.max(), 200)
    bounds = list(FC.estimate_boundaries_midpoint(E, y))
    for _ in range(3):
        for bi in range(K - 1):
            best_b, best_s = bounds[bi], -1
            for c in cands:
                t = list(bounds)
                t[bi] = c
                if bi > 0 and t[bi] <= t[bi - 1]:
                    continue
                if bi < K - 2 and t[bi] >= t[bi + 1]:
                    continue
                s = np.mean([bacc(yy, FC.predict_with_boundaries(ee, t)) for ee, yy in zip(Es, ys)])
                if s > best_s:
                    best_s, best_b = s, c
            bounds[bi] = best_b
    return bounds


# ---------------------------------------------------------------- helpers
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def load():
    z = np.load(NPZ)
    D = {}
    for d in DOMS:
        for s in ('train', 'crossval'):
            lg = z[f'{d}/{s}/logits'].astype(np.float64)
            D[d, s] = dict(feats=z[f'{d}/{s}/feats'], logits=lg, y=z[f'{d}/{s}/labels'],
                           E=softmax(lg) @ np.arange(K))
    return D, z['W'], z['b']


def verdict(deltas, n_need):
    m = float(np.mean(deltas))
    npos = int(sum(x > 0 for x in deltas))
    if m >= 0.02 and npos >= n_need:
        v = 'per-site boundary needed'
    elif m >= 0.02:
        v = f'criterion not met (mean >= +0.02, positive {npos}/{len(deltas)})'
    elif m >= 0:
        v = 'small difference'
    else:
        v = 'not needed'
    return m, npos, v


def strat_boot(y, rng):
    return np.concatenate([rng.choice(np.where(y == c)[0], size=(y == c).sum(), replace=True)
                           for c in range(K) if (y == c).any()])


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), 'w') as f:
        f.write(','.join(header) + '\n')
        for r in rows:
            f.write(','.join('' if v is None else (f'{v:.6g}' if isinstance(v, float) else str(v))
                             for v in r) + '\n')


# ---------------------------------------------------------------- main
def main():
    t0 = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    frozen = os.path.join(OUT, 'README_prereg_frozen.md')
    assert hashlib.sha256(open(frozen, 'rb').read()).hexdigest() == PREREG_SHA, 'prereg changed'
    pm = json.load(open(os.path.join(OUT, 'outputs', 'prep_manifest.json')))
    assert all(pm['log_checks'].values()), 'prep log check failed'
    D, W, _ = load()
    tr = {d: D[d, 'train'] for d in DOMS}
    cv = {d: D[d, 'crossval'] for d in DOMS}
    V = {}

    # ---- fast search == original FC.oracle_boundaries on the full-data fits
    chk = []
    for basis, S in (('train', tr), ('crossval', cv)):
        for d in DOMS:
            a, b = fit_c2(S[d]['E'], S[d]['y']), FC.oracle_boundaries(S[d]['E'], S[d]['y'])
            chk.append((basis, 'C2', d, float(np.max(np.abs(np.subtract(a, b)))), bool(np.allclose(a, b, 0, 0))))
        a = fit_c1([S[d]['E'] for d in DOMS], [S[d]['y'] for d in DOMS])
        b = fit_c1_slow([S[d]['E'] for d in DOMS], [S[d]['y'] for d in DOMS])
        chk.append((basis, 'C1', 'all6', float(np.max(np.abs(np.subtract(a, b)))), bool(np.allclose(a, b, 0, 0))))
    write_csv('check_fast_vs_original.csv', ['basis', 'cond', 'domain', 'max_abs_diff', 'identical'], chk)
    print('fast==original:', all(c[-1] for c in chk), flush=True)
    orig = lambda E, y: FC.oracle_boundaries(E, y)  # noqa: E731  main table uses the original

    # ---- Part 1: train fit
    rows1 = []
    for d in DOMS:
        t, c = tr[d], cv[d]
        aucs = [float(roc_auc_score(t['y'][np.isin(t['y'], [k, k + 1])] == k + 1,
                                    t['E'][np.isin(t['y'], [k, k + 1])])) for k in range(K - 1)]
        b_tr = bacc(t['y'], t['logits'].argmax(1))
        b_cv = bacc(c['y'], c['logits'].argmax(1))
        rows1.append([d, len(t['y']), b_tr, *aucs, int(b_tr >= MEMO_THR), len(c['y']), b_cv,
                      BEST_CV_ARGMAX[d], b_cv - BEST_CV_ARGMAX[d]])
    write_csv('part1_train_fit.csv',
              ['domain', 'n_train', 'train_argmax_bacc', 'train_auc_0v1', 'train_auc_1v2', 'train_auc_2v3',
               'train_auc_3v4', 'memorised_ge_0.95', 'n_crossval', 'crossval_argmax_bacc_last',
               'crossval_argmax_bacc_best_ckpt', 'last_minus_best'], rows1)
    V['memorised_domains'] = [r[0] for r in rows1 if r[7]]

    # ---- Part 2: fit on train, evaluate on crossval
    c2_tr = {d: orig(tr[d]['E'], tr[d]['y']) for d in DOMS}
    c1_tr = fit_c1([tr[d]['E'] for d in DOMS], [tr[d]['y'] for d in DOMS])
    bias = {d: FCE.optimize_bias_only(W, tr[d]['feats'], tr[d]['y']) for d in DOMS}
    rows2, delta = [], {}
    for d in DOMS:
        c, y = cv[d], cv[d]['y']
        r = dict(C0=bacc(y, c['logits'].argmax(1)),
                 C1=bacc(y, FC.predict_with_boundaries(c['E'], c1_tr)),
                 C2=bacc(y, FC.predict_with_boundaries(c['E'], c2_tr[d])),
                 C3=bacc(y, FCE.predict_ce(c['feats'], W, bias[d])))
        delta[d] = r['C2'] - r['C1']
        rows2.append([d, len(y), r['C0'], r['C1'], r['C2'], r['C3'], delta[d]])
    for tag, ds in (('mean6', DOMS), ('mean5_noIDRID', DOMS5)):
        rows2.append([tag, None] + [float(np.mean([r[i] for r in rows2[:6] if r[0] in ds])) for i in range(2, 7)])
    write_csv('part2_conditions.csv', ['domain', 'n_crossval', 'C0_argmax', 'C1_common', 'C2_perdomain',
                                       'C3_bias_ce', 'delta_C2_minus_C1'], rows2)
    V['part2_6'] = verdict([delta[d] for d in DOMS], 5)
    V['part2_5'] = verdict([delta[d] for d in DOMS5], 4)

    # train in-sample (for the "clearly better" side-by-side)
    dtr = {d: bacc(tr[d]['y'], FC.predict_with_boundaries(tr[d]['E'], c2_tr[d]))
           - bacc(tr[d]['y'], FC.predict_with_boundaries(tr[d]['E'], c1_tr)) for d in DOMS}
    V['train_insample'] = verdict([dtr[d] for d in DOMS], 5)
    write_csv('train_vs_crossval_clear.csv',
              ['domain', 'delta_train_insample', 'delta_crossval'],
              [[d, dtr[d], delta[d]] for d in DOMS]
              + [['mean6', float(np.mean(list(dtr.values()))), float(np.mean(list(delta.values())))],
                 ['clear (mean>=.02 & pos>=5/6)', int(V['train_insample'][2] == 'per-site boundary needed'),
                  int(V['part2_6'][2] == 'per-site boundary needed')]])

    # ---- Part 3: crossval half/half cross-fit x20
    rng3 = np.random.default_rng(SEED)
    acc3 = {d: {k: [] for k in ('C0', 'C1', 'C2', 'D')} for d in DOMS}
    for _ in range(N_SPLIT):
        halves = {}
        for d in DOMS:
            y = cv[d]['y']
            A = []
            for c in range(K):
                idx = rng3.permutation(np.where(y == c)[0])
                A.extend(idx[:len(idx) // 2])
            A = np.sort(np.array(A, int))
            halves[d] = (A, np.setdiff1d(np.arange(len(y)), A))
        for fi, ei in ((0, 1), (1, 0)):
            sub = lambda d, h: (cv[d]['E'][halves[d][h]], cv[d]['y'][halves[d][h]])  # noqa: E731
            c1 = fit_c1([sub(d, fi)[0] for d in DOMS], [sub(d, fi)[1] for d in DOMS])
            for d in DOMS:
                c2 = fit_c2(*sub(d, fi))
                Ee, ye = sub(d, ei)
                b0 = bacc(ye, cv[d]['logits'][halves[d][ei]].argmax(1))
                b1 = bacc(ye, FC.predict_with_boundaries(Ee, c1))
                b2 = bacc(ye, FC.predict_with_boundaries(Ee, c2))
                for k, v in (('C0', b0), ('C1', b1), ('C2', b2), ('D', b2 - b1)):
                    acc3[d][k].append(v)
    rows3 = [[d, len(acc3[d]['D'])] + [float(np.mean(acc3[d][k])) for k in ('C0', 'C1', 'C2', 'D')]
             + [float(np.std(acc3[d]['D'], ddof=1)), int(sum(x > 0 for x in acc3[d]['D']))] for d in DOMS]
    for tag, ds in (('mean6', DOMS), ('mean5_noIDRID', DOMS5)):
        rows3.append([tag, None] + [float(np.mean([r[i] for r in rows3[:6] if r[0] in ds])) for i in range(2, 6)]
                     + [None, None])
    write_csv('part3_crossfit.csv', ['domain', 'n_evals', 'C0_argmax', 'C1_common', 'C2_perdomain',
                                     'delta_C2_minus_C1', 'delta_sd_over_evals', 'n_evals_delta_pos'], rows3)
    d3 = {r[0]: r[5] for r in rows3[:6]}
    V['part3_6'] = verdict([d3[d] for d in DOMS], 5)
    V['part3_5'] = verdict([d3[d] for d in DOMS5], 4)

    # ---- Part 4: cut positions with bootstrap CIs
    rng4 = np.random.default_rng(SEED)
    point = {'train': (c2_tr, c1_tr),
             'crossval': ({d: orig(cv[d]['E'], cv[d]['y']) for d in DOMS},
                          fit_c1([cv[d]['E'] for d in DOMS], [cv[d]['y'] for d in DOMS]))}
    boots = {}
    for basis, S in (('train', tr), ('crossval', cv)):
        bs = {d: np.zeros((N_BOOT, 4)) for d in DOMS + ['C1']}
        for i in range(N_BOOT):
            Es, ys = [], []
            for d in DOMS:
                ix = strat_boot(S[d]['y'], rng4)
                Es.append(S[d]['E'][ix])
                ys.append(S[d]['y'][ix])
                bs[d][i] = fit_c2(Es[-1], ys[-1])
            bs['C1'][i] = fit_c1(Es, ys)
        boots[basis] = bs
        print(f'bootstrap {basis} done', flush=True)
    rows4, ci = [], {}
    for basis in ('train', 'crossval'):
        c2p, c1p = point[basis]
        for who in DOMS + ['C1']:
            pt = c1p if who == 'C1' else c2p[who]
            lo, hi = np.percentile(boots[basis][who], [2.5, 97.5], axis=0)
            ci[basis, who] = (lo, hi)
            for k in range(4):
                rows4.append([basis, 'C1_common' if who == 'C1' else 'C2', who, k + 1,
                              float(pt[k]), float(lo[k]), float(hi[k])])
    write_csv('part4_boundaries.csv', ['basis', 'cond', 'domain', 'cut', 'point', 'ci_lo', 'ci_hi'], rows4)
    rows_ov = []
    for basis in ('train', 'crossval'):
        for k in range(4):
            n15 = n10 = 0
            for i, a in enumerate(DOMS):
                for b in DOMS[i + 1:]:
                    (la, ha), (lb, hb) = ci[basis, a], ci[basis, b]
                    sep = la[k] > hb[k] or lb[k] > ha[k]
                    n15 += sep
                    n10 += sep and 'IDRID' not in (a, b)
            rows_ov.append([basis, k + 1, n15, 15, n10, 10])
    write_csv('part4_ci_nonoverlap.csv', ['basis', 'cut', 'n_pairs_disjoint', 'of', 'n_pairs_disjoint_noIDRID', 'of_noIDRID'], rows_ov)

    # order quality on crossval, no calibration
    rows_oq = []
    for d in DOMS:
        E, y = cv[d]['E'], cv[d]['y']
        cum = [float(roc_auc_score(y >= k, E)) for k in range(1, K)]
        adj = [float(roc_auc_score(y[np.isin(y, [k, k + 1])] == k + 1, E[np.isin(y, [k, k + 1])]))
               for k in range(K - 1)]
        gm = [float(E[y == c].mean()) for c in range(K)]
        inv = int(sum(gm[c + 1] <= gm[c] for c in range(K - 1)))
        rows_oq.append([d, *cum, float(np.mean(cum)), *adj, float(spearmanr(E, y)[0]), *gm,
                        'yes' if inv == 0 else 'no', inv])
    write_csv('part4_order_quality.csv',
              ['domain', 'auc_cut1_0v1234', 'auc_cut2_01v234', 'auc_cut3_012v34', 'auc_cut4_0123v4', 'auc_cut_mean',
               'auc_adj_0v1', 'auc_adj_1v2', 'auc_adj_2v3', 'auc_adj_3v4', 'spearman_rho',
               'meanE_g0', 'meanE_g1', 'meanE_g2', 'meanE_g3', 'meanE_g4', 'monotone', 'n_inversions'], rows_oq)

    # ---- figure
    fig, ax = plt.subplots(figsize=(8, 5.6))
    who_all = DOMS + ['C1']
    col = {'train': '#2a6fdb', 'crossval': '#e0772d'}
    for r, who in enumerate(who_all):
        yy = len(who_all) - 1 - r
        for basis, off, mk in (('train', 0.14, 'o'), ('crossval', -0.14, 's')):
            pt = point[basis][1] if who == 'C1' else point[basis][0][who]
            lo, hi = ci[basis, who]
            ax.errorbar(pt, [yy + off] * 4, xerr=[np.subtract(pt, lo), np.subtract(hi, pt)], fmt=mk,
                        ms=5, color=col[basis], elinewidth=2, capsize=0,
                        label=f'{basis} basis' if r == 0 else None)
    ax.set_yticks(range(len(who_all)))
    ax.set_yticklabels(['C1 common'] + DOMS[::-1])
    for x in (0.5, 1.5, 2.5, 3.5):
        ax.axvline(x, color='#bbbbbb', lw=0.8, ls=':', zorder=0)
    ax.set_xlim(0, 4)
    ax.set_xlabel('E = Σ j·p_j  (cuts 1–4, 95% bootstrap CI)')
    ax.set_title('GDRNet all-6 (last epoch): per-domain C2 cuts vs common C1 cuts')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig_boundaries.{ext}'), dpi=200)

    # ---- verdicts
    vr = []
    for key, lab in (('part2_6', 'Part2 main (6)'), ('part2_5', 'Part2 aux (5, no IDRiD)'),
                     ('part3_6', 'Part3 crossfit (6)'), ('part3_5', 'Part3 crossfit (5, no IDRiD)'),
                     ('train_insample', 'train in-sample (6)')):
        m, npos, v = V[key]
        vr.append([lab, m, npos, v])
    vr.append(['Part3 agrees with Part2 (6)', None, None, 'yes' if V['part3_6'][2] == V['part2_6'][2] else 'no'])
    vr.append(['Part3 agrees with Part2 (5)', None, None, 'yes' if V['part3_5'][2] == V['part2_5'][2] else 'no'])
    write_csv('verdicts.csv', ['item', 'mean_delta', 'n_pos', 'verdict'], vr)
    for r in vr:
        print(r, flush=True)
    print('memorised:', V['memorised_domains'], flush=True)

    me = os.path.abspath(__file__)
    with open(os.path.join(OUT, 'manifest.json'), 'w') as f:
        json.dump(dict(script=os.path.relpath(me, REPO),
                       script_sha256=hashlib.sha256(open(me, 'rb').read()).hexdigest(),
                       prereg='README_prereg_frozen.md', prereg_sha256=PREREG_SHA,
                       input=NPZ, input_sha256=hashlib.sha256(open(NPZ, 'rb').read()).hexdigest(),
                       run='20260909_GDRNet_ce_resnet50_all6 (last/ = epoch 100)',
                       seed=SEED, n_boot=N_BOOT, n_split=N_SPLIT, fast_equals_original=all(c[-1] for c in chk),
                       c1_train=list(map(float, c1_tr)), c2_train={d: list(map(float, v)) for d, v in c2_tr.items()},
                       bias_c3={d: v.tolist() for d, v in bias.items()},
                       start=t0, finish=time.strftime('%Y-%m-%d %H:%M:%S %Z')), f, indent=1)


if __name__ == '__main__':
    main()
