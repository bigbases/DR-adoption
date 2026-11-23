"""E28: referral threshold rules with a margin (T0 / T1 Clopper-Pearson / T2 0.90). Pre-registered:
analyses/E28/README_prereg_frozen.md. CPU only, saved P(y>=2) only.

  $E python experiments/E28_review/e28_thresholds.py run [--procs 40]
  $E python experiments/E28_review/e28_thresholds.py synthetic --out <scratch> [--nboot 200]   (random scores)
"""
import argparse
import json
import os
import sys
import warnings
import zlib
from multiprocessing import Pool

import numpy as np
from scipy.stats import beta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import review_common as R  # noqa: E402

OUT = f'{R.A}/E28'
PREREG_SHA = 'eae781eaef3db572934a12a6f46b92121bd1cf0d10cae08263779e099e106713'
LABS = ['k5', 'k10', 'k20', 'half']
RULES = ['T0', 'T1', 'T2']
METRICS = ['sens', 'spec', 'rbacc', 'success']
G = dict(B=2000, synthetic=False)


def thr_frac(p2, pos, num):
    v = np.sort(p2[pos])[::-1]
    if len(v) == 0:
        return -np.inf
    return v[-(-num * len(v) // 100) - 1]


def thr_t1(p2, pos):
    v = np.sort(p2[pos])[::-1]
    n = len(v)
    for j in range(1, n + 1):
        if beta.ppf(0.05, j, n - j + 1) >= 0.85:
            return v[j - 1], False
    return -np.inf, True


def rules(p2c, posc):
    t1, all1 = thr_t1(p2c, posc)
    return {'T0': thr_frac(p2c, posc, 85), 'T1': t1, 'T2': thr_frac(p2c, posc, 90)}, all1


def evaluate(units, P2, pos, W, counts):
    """units: list of (cal idx, eval bool mask). -> res {(rule, metric): (pt, reps)}, n_t1_all."""
    U = len(units)
    acc = {(r, m): np.full((W.shape[0], U), np.nan) for r in RULES for m in METRICS}
    n_all = 0
    for ui, (cal, ev) in enumerate(units):
        th, all1 = rules(P2[cal], pos[cal])
        n_all += all1
        We = W[:, ev]
        for r in RULES:
            d = R.L23.eval_rows(We, None, pos[ev], P2[ev] >= th[r])
            for m in METRICS:
                acc[(r, m)][:, ui] = d[m]
    for r in ('T1', 'T2'):
        for m in METRICS:
            acc[(f'{r}-T0', m)] = acc[(r, m)] - acc[('T0', m)]
    return {k: R.L23.reduce(M, counts) for k, M in acc.items()}, n_all


def public_job(args):
    cell, site, src, path = args
    d = R.load_public(path)
    z, meta, pos = d['z'], d['meta'], d['pos']
    P2 = d['P2']
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(path.encode()))
        P2 = 1 / (1 + np.exp(-(d['y'] - 1.6 + rng.normal(0, 1.2, len(pos)))))
    W = R.C18.img_weights(meta)[:G['B'] + 1]
    out = {}
    for lab in LABS:
        ul = R.C18.units(meta, lab)
        units = [(R.C18.labelled_items(z, meta, rep, li), z['eval_mask'][rep]) for rep, li in ul]
        counts = R.C18.unit_counts(len(ul), meta['set_code'], meta['dom_idx'], lab)[:G['B'] + 1]
        res, n_all = evaluate(units, P2, pos, W, counts)
        out[lab] = (res, n_all, len(units))
    return cell, site, src, out


def nmc_job(args):
    cell, src, run = args
    data, sd = R.nmc_set(G['B'])
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(run.encode()))
        y = sd['y']
        P2 = 1 / (1 + np.exp(-(y - 1.6 + rng.normal(0, 1.2, len(y)))))
        pos = y >= 2
    else:
        d = R.load_nmc(cell, run)
        P2, pos = d['P2'], d['pos']
    out = {}
    for lab in LABS:
        U = sd['units'][lab]
        units = [(u['cal'], u['ev']) for u in U]
        counts = R.counts_from_index(sd['R'][lab], len(U))
        res, n_all = evaluate(units, P2, pos, sd['W2'], counts)
        out[lab] = (res, n_all, len(units))
    return cell, 'NMC', src, out


def verdict(rule, metric, lo, hi):
    if rule in ('T1-T0', 'T2-T0') and metric == 'success':
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return '추정 불가'
        return '여유 규칙이 목표 만족을 높임' if lo > 0 else ('여유 규칙이 목표 만족을 낮춤' if hi < 0 else '차이 불명확')
    return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--procs', type=int, default=40)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--nboot', type=int, default=2000)
    a = ap.parse_args()
    R.check_env()
    R.prereg_ok(OUT, PREREG_SHA)
    if a.stage == 'synthetic':
        assert not a.out.startswith(R.A)
        G.update(synthetic=True, B=a.nboot)
    else:
        assert a.out == OUT and a.nboot == 2000
        lock = os.path.join(OUT, 'ran.json')
        assert not os.path.exists(lock)
        json.dump(dict(start=R.C21.now(), prereg_sha256=PREREG_SHA), open(lock, 'w'))
    os.makedirs(a.out, exist_ok=True)
    t0 = R.C21.now()
    R.nmc_set(G['B'])
    jobs = [('pub', (c, s, src, p)) for c in R.CELLS for s, src, p in R.public_jobs(c)] + \
           [('nmc', (c, src, run)) for c in R.CELLS for src, run in R.nmc_runs(c)]
    with Pool(a.procs) as pool:
        res = pool.map(run_any, jobs, chunksize=1)
    rows = []
    groups = {'threshold 문제 묶음(APTOS·IDRID·MESSIDOR)': R.THRESH_GROUP, 'GDRBench 평균(FGADR 제외)': R.GDR5,
              'FGADR': ['FGADR'], 'DDR(6개 평균)': ['DDR'], 'NMC(6개 평균)': ['NMC']}
    for cell in R.CELLS:
        mine = [r for r in res if r[0] == cell]
        targets = {}
        for _, site, src, out in mine:
            targets.setdefault(site, []).append(out)
        units_info = {}
        for lab in LABS:
            per_site = {}
            for site, outs in targets.items():
                keys = outs[0][lab][0].keys()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    per_site[site] = {k: (float(np.nanmean([o[lab][0][k][0] for o in outs])),
                                          np.nanmean(np.stack([o[lab][0][k][1] for o in outs]), 0)) for k in keys}
                units_info[(site, lab)] = (sum(o[lab][1] for o in outs), sum(o[lab][2] for o in outs))
            named = {**{f'기관: {s}': [s] for s in per_site}, **groups}
            for gname, sites in named.items():
                for (rule, metric) in per_site[sites[0]]:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)
                        pt = float(np.nanmean([per_site[s][(rule, metric)][0] for s in sites]))
                        reps = np.nanmean(np.stack([per_site[s][(rule, metric)][1] for s in sites]), 0)
                    lo, hi = R.ci(reps)
                    n_all = sum(units_info[(s, lab)][0] for s in sites)
                    n_u = sum(units_info[(s, lab)][1] for s in sites)
                    rows.append(dict(cell=cell, label_amount=lab, target=gname, rule=rule, metric=metric, estimate=pt,
                                     lo=lo, hi=hi, verdict=verdict(rule, metric, lo, hi),
                                     t1_refer_all_units=n_all if rule == 'T1' and metric == 'success' else '',
                                     n_units=n_u))
    R.C21.write_csv(os.path.join(a.out, 'e28_results.csv'), rows)
    json.dump(dict(start=t0, end=R.C21.now(), prereg_sha256=PREREG_SHA, B=G['B'], synthetic=G['synthetic'],
                   script_sha256=R.C21.sha(os.path.abspath(__file__)), n_jobs=len(jobs)),
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print('done', len(rows))


def run_any(job):
    return public_job(job[1]) if job[0] == 'pub' else nmc_job(job[1])


if __name__ == '__main__':
    main()
