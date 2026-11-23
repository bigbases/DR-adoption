"""
Pure criteria shift on fixed images: Retinal-Lesions (= GDRBench RLDR, 1,593 imgs)
graded twice (EyePACS original vs 45-expert consensus).

Scores s = w^T f are recovered from the saved single-source CORAL outputs
(results/coral/*source_*/all_domains.npz; last-epoch models, same files as
Table fewshot). No GPU is used.

With s fixed, the CORAL loss separates over thresholds, so each bias is the
1-D MLE solving  sum_i sigmoid(s_i + b_k) = #{y_i > k}.  P(y>k) = sigmoid(s + b_k),
hence b_1 > b_2 > b_3 > b_4.

Usage:
    python experiments/E10_criteria_shift/analyze_criteria_shift.py
"""
import csv
import json
import os

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import spearmanr

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(PROJ, 'results', 'criteria_shift')
DOMS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
SOURCES = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR']
BACKBONES = {'resnet50': '', 'vit': 'vit_', 'retfound': 'retfound_'}
# Decided after seeing rho (see results README): FGADR sources fail the
# order-preservation check (predicted in advance); 0.3 cut-off chosen post hoc.
RHO_MIN = 0.3
K = 5
N_BOOT = 1000
SEED = 0
GRADES_CSV = os.path.join(
    PROJ, 'datasets/_downloads/retinal_lesions_raw/retinal-lesions-v20191227/'
          'retinal-lesions-v20191227/dr_grades.csv')


def read_split(dname):
    rows = []
    for sp in ['train', 'crossval']:
        with open(os.path.join(PROJ, 'datasets/GDRBench/splits', f'{dname}_{sp}.txt')) as f:
            rows += [(l.split()[0], int(l.split()[1]), sp) for l in f if l.strip()]
    return rows


def fit_bias(s, y):
    """CORAL-loss MLE of b_1..b_4 with s fixed."""
    b = np.empty(K - 1)
    for k in range(K - 1):
        n_pos = (y > k).sum()
        if n_pos == 0 or n_pos == len(y):
            b[k] = np.nan
            continue
        f = lambda t: expit(s + t).sum() - n_pos
        lo, hi = -s.max() - 50, -s.min() + 50
        b[k] = brentq(f, lo, hi, xtol=1e-10)
    return b


def recover_scores(npz):
    """s = w^T f by least squares on logit_1 = w^T f + b_1 (exact, resid ~1e-6)."""
    F, L = npz['feats'].astype(np.float64), npz['logits'].astype(np.float64)
    X = np.c_[F, np.ones(len(F))]
    sol, *_ = np.linalg.lstsq(X, L[:, 0], rcond=None)
    s = F @ sol[:-1]
    resid = float(np.abs(X @ sol - L[:, 0]).max())
    b_train = sol[-1] + (L[0] - L[0, 0])
    return s, b_train, resid


def main():
    os.makedirs(OUT, exist_ok=True)

    # --- Label sets on the RLDR image order ---
    with open(GRADES_CSV) as f:
        G = {r['image id']: (int(r['kaggle label']), int(r['our label']))
             for r in csv.DictReader(f)}
    rl = read_split('RLDR')
    ids = [os.path.basename(p)[:-4] for p, _, _ in rl]
    assert len(set(ids)) == 1593 and all(i in G for i in ids)
    yE = np.array([G[i][0] for i in ids])
    yC = np.array([G[i][1] for i in ids])
    assert np.array_equal(yC, np.array([y for _, y, _ in rl]))  # RLDR = consensus

    splits = {d: read_split(d) for d in DOMS}
    results, scores_out = [], {}
    rng_master = np.random.RandomState(SEED)
    boot_idx = rng_master.randint(0, 1593, size=(N_BOOT, 1593))  # shared by all models

    for bb, pre in BACKBONES.items():
        for src in SOURCES:
            npz = np.load(os.path.join(PROJ, 'results/coral', f'{pre}source_{src}', 'all_domains.npz'))
            s_all, b_train, resid = recover_scores(npz)
            D, Y = npz['domains'], npz['labels'].astype(int)
            names = list(npz['domain_names'])
            assert names == DOMS

            m_r = np.where(D == DOMS.index('RLDR'))[0]
            s = s_all[m_r]
            assert np.array_equal(Y[m_r], yC)
            key = f'{bb}/{src}'
            scores_out[key] = s.astype(np.float32)

            bE, bC = fit_bias(s, yE), fit_bias(s, yC)
            sd = s.std()
            rhoE, rhoC = spearmanr(s, yE)[0], spearmanr(s, yC)[0]

            # --- Paired bootstrap (same indices for both label sets) ---
            bs = np.empty((N_BOOT, 3, K - 1))  # dE, dC, delta_norm
            brho = np.empty((N_BOOT, 3))
            for r, idx in enumerate(boot_idx):
                ss = s[idx]
                e, c = fit_bias(ss, yE[idx]), fit_bias(ss, yC[idx])
                bs[r, 0], bs[r, 1] = e, c
                bs[r, 2] = (e - c) / ss.std()
                re_, rc_ = spearmanr(ss, yE[idx])[0], spearmanr(ss, yC[idx])[0]
                brho[r] = [re_, rc_, rc_ - re_]
            ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]

            # --- Cross-dataset boundaries (same estimator, same model) ---
            b_ds = {}
            for i, dn in enumerate(DOMS):
                if dn == 'RLDR':
                    continue  # identical images/labels to consensus set
                m = np.where(D == i)[0]
                lab = np.array([y for _, y, _ in splits[dn]])
                assert np.array_equal(Y[m], lab)
                if dn == src:
                    cv = np.array([sp == 'crossval' for _, _, sp in splits[dn]])
                    m, lab = m[cv], lab[cv]
                b_ds[dn] = fit_bias(s_all[m], lab)
            pair_abs = []
            dl = list(b_ds)
            for a in range(len(dl)):
                for b2 in range(a + 1, len(dl)):
                    pair_abs.append({'pair': f'{dl[a]}-{dl[b2]}',
                                     'abs_db_norm': (np.abs(b_ds[dl[a]] - b_ds[dl[b2]]) / sd).tolist()})
            P = np.array([p['abs_db_norm'] for p in pair_abs])

            dn_ = (bE - bC) / sd
            res = {
                'backbone': bb, 'source': src,
                'included': bool(rhoC >= RHO_MIN),
                'lstsq_resid': resid, 'b_train': b_train.tolist(),
                'std_s': float(sd),
                'bE': bE.tolist(), 'bC': bC.tolist(),
                'bE_ci': [ci(bs[:, 0, k]) for k in range(K - 1)],
                'bC_ci': [ci(bs[:, 1, k]) for k in range(K - 1)],
                'order_ok_E': bool(np.all(np.diff(bE) < 0)),
                'order_ok_C': bool(np.all(np.diff(bC) < 0)),
                'order_ok_boot': bool(np.all(np.diff(bs[:, :2], axis=2) < 0)),
                'delta_raw': (bE - bC).tolist(),
                'delta_norm': dn_.tolist(),
                'delta_norm_ci': [ci(bs[:, 2, k]) for k in range(K - 1)],
                'argmax_delta': int(np.argmax(dn_)) + 1,  # 1-based threshold index
                'argmax_boot_freq': np.bincount(np.argmax(bs[:, 2], axis=1), minlength=K - 1).tolist(),
                'rhoE': float(rhoE), 'rhoC': float(rhoC),
                'rhoE_ci': ci(brho[:, 0]), 'rhoC_ci': ci(brho[:, 1]),
                'rho_diff_ci': ci(brho[:, 2]),
                'b_datasets': {k: v.tolist() for k, v in b_ds.items()},
                'cross_pairs': pair_abs,
                'cross_abs_norm_min': P.min(axis=0).tolist(),
                'cross_abs_norm_median': np.median(P, axis=0).tolist(),
                'cross_abs_norm_max': P.max(axis=0).tolist(),
                'crit_pct_rank': [float((P[:, k] < abs(dn_[k])).mean()) for k in range(K - 1)],
            }
            results.append(res)
            print(f"{bb:9s}{src:9s} inc={res['included']!s:5s} rhoE={rhoE:.3f} rhoC={rhoC:.3f} "
                  f"order={res['order_ok_E'] and res['order_ok_C']}/{res['order_ok_boot']} "
                  f"dnorm={np.round(dn_, 3)} argmax=b{res['argmax_delta']} "
                  f"cross_med={np.round(res['cross_abs_norm_median'], 3)}")

    np.savez_compressed(os.path.join(OUT, 'retlesion_scores.npz'),
                        yE=yE, yC=yC, ids=np.array(ids), **scores_out)
    with open(os.path.join(OUT, 'criteria_shift.json'), 'w') as f:
        json.dump({'n_boot': N_BOOT, 'seed': SEED, 'rho_min_posthoc': RHO_MIN,
                   'results': results}, f, indent=1)
    print(f'saved -> {OUT}')


if __name__ == '__main__':
    main()
