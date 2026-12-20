"""unstratified_sampling: agreement of the Step 1 diagnosis on random samples drawn without grade stratification.
Plan: sha256 in preregistration/unstratified_sampling/prereg_record.json (plan not distributed). CPU only, saved scores only;
rq2_label_budget / lib_review functions unchanged.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq2_unstratified.py run [--procs 40]
  ... synthetic --out <scratch> [--nboot 200]   (random scores, results discarded)

Public: n images at random from the adjustment side of each split, whatever their grade (sizes that exceed the
adjustment side of a site are left out for that site). NMC: patients of the adjustment side in random order, all
their images, until the cumulative image count reaches m (last patient included).
Unit judgement and truth as in label_amount task 1 (Spec85 on the sample, weight 1; truth = step1_diagnosis on all
images). Agreement balanced accuracy with unit resampling (2,000). Unjudgeable samples (one class missing): main
analysis = disagreement, secondary = left out (as in label_amount), with their proportion.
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
import zlib
from multiprocessing import Pool

import numpy as np

import lib_review as R  # noqa: E402
import rq2_label_budget as T29  # noqa: E402

OUT = f'{R.A}/unstratified_sampling'
PREREG_SHA = 'cf702833fdecfa64e3c00afcab483f6f1a02efcc7403e82551e36561c5899830'
SEED, SC = 20261219, 38
SIZES_PUB = [25, 50, 100, 250, 500, 750, 1000, 1500]
SIZES_NMC = [15, 30, 60, 150, 300, 500, 750]
SCORES = ['E', 'P2']
G = dict(B=2000, synthetic=False)


def judge(score, pos):
    """1 = ordering problem, 0 = reachable, nan = unjudgeable (a class missing)."""
    if not (pos.any() and (~pos).any()):
        return np.nan
    return float(R.DIAG.spec85(score, pos, np.ones((1, len(score)), int))[0] < 0.825)


def mult_counts(U, seed):
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones((1, U)), rng.multinomial(U, np.full(U, 1.0 / U), size=G['B'])]).astype(np.float64)


def public_job(args):
    cell, site, src, path = args
    d = R.load_public(path)
    z, meta, y, pos = d['z'], d['meta'], d['y'], d['pos']
    sc = {'E': d['E'], 'P2': d['P2']}
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(path.encode()))
        e = np.clip(y + rng.normal(0, 1.0 + 0.6 * (site in R.ORDER_SITES), len(y)), 0, 4)
        sc = {'E': e, 'P2': 1 / (1 + np.exp(-(e - 1.6) * 2))}
    code, di = meta['set_code'], meta['dom_idx']
    cal_n = [int(z['cal_mask'][rep].sum()) for rep in range(meta['n_split'])]
    res = {}
    for n in SIZES_PUB:
        if min(cal_n) < n:
            res[n] = None
            continue
        U = []
        for rep in range(meta['n_split']):
            cal = np.nonzero(z['cal_mask'][rep])[0]
            for dr in range(meta['n_draw']):
                rng = np.random.default_rng([SEED, SC, 1, code, di, rep, n, dr])
                U.append(np.sort(rng.choice(cal, n, replace=False)))
        J = {s: np.array([judge(sc[s][u], pos[u]) for u in U]) for s in SCORES}
        res[n] = (J, mult_counts(len(U), [SEED, SC, 3, code, di, n]), dict(min_cal=min(cal_n), n_units=len(U)))
    return cell, site, src, res


_NU = {}


def nmc_units(m):
    if m not in _NU:
        data, sd = R.nmc_set(G['B'])
        pats = sd['pats']
        U = []
        for u in sd['units']['half']:
            cal = u['cal']
            cand = sorted(set(pats[cal]))
            assert len(cal) >= m
            for dr in range(R.NMCA.N_DRAW):
                rng = np.random.default_rng([SEED, SC, 2, u['split'], m, dr])
                chosen = []
                for j in rng.permutation(len(cand)):
                    chosen += list(cal[pats[cal] == cand[j]])
                    if len(chosen) >= m:
                        break
                U.append(np.array(sorted(chosen)))
        Ri = np.random.default_rng([SEED, SC, 4, m]).integers(0, len(U), (G['B'], len(U)))
        _NU[m] = (U, R.counts_from_index(Ri, len(U)))
    return _NU[m]


def nmc_job(args):
    cell, src, run = args
    data, sd = R.nmc_set(G['B'])
    y = sd['y']
    pos = y >= 2
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(run.encode()))
        e = np.clip(y + rng.normal(0, 1.4, len(y)), 0, 4)
        sc = {'E': e, 'P2': 1 / (1 + np.exp(-(e - 1.6) * 2))}
    else:
        d = R.load_nmc(cell, run)
        sc = {'E': d['E'], 'P2': d['P2']}
    res = {}
    for m in SIZES_NMC:
        U, counts = nmc_units(m)
        J = {s: np.array([judge(sc[s][u], pos[u]) for u in U]) for s in SCORES}
        res[m] = (J, counts, dict(n_units=len(U), mean_images=float(np.mean([len(u) for u in U])),
                                  mean_patients=float(np.mean([len(set(sd['pats'][u])) for u in U]))))
    return cell, 'NMC', src, res


def run_any(job):
    return public_job(job[1]) if job[0] == 'pub' else nmc_job(job[1])


def agree(items, undef_as_wrong):
    """items: list of (judgement (U,), truth 0/1, counts (B+1, U)) -> dict of (B+1,) arrays."""
    tot = {k: 0.0 for k in ('oo', 'ro', 'rr', 'or', 'und', 'n')}
    for j, tr, c in items:
        if not np.isfinite(tr):
            continue
        ok = np.isfinite(j)
        jo, jr, und = (ok & (j == 1)).astype(float), (ok & (j == 0)).astype(float), (~ok).astype(float)
        wrong_o, wrong_r = (jr + und, jo + und) if undef_as_wrong else (jr, jo)
        t = float(tr)
        tot['oo'] = tot['oo'] + (c * jo * t).sum(1)
        tot['ro'] = tot['ro'] + (c * wrong_o * t).sum(1)
        tot['rr'] = tot['rr'] + (c * jr * (1 - t)).sum(1)
        tot['or'] = tot['or'] + (c * wrong_r * (1 - t)).sum(1)
        tot['und'] = tot['und'] + (c * und).sum(1)
        tot['n'] = tot['n'] + c.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        sens = tot['oo'] / (tot['oo'] + tot['ro'])
        spec = tot['rr'] / (tot['rr'] + tot['or'])
        return dict(agree_sens=sens, agree_spec=spec, agree_bacc=(sens + spec) / 2, unjudgeable_rate=tot['und'] / tot['n'])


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
        json.dump(dict(start=R.NMC.now(), prereg_sha256=PREREG_SHA), open(lock, 'w'))
    os.makedirs(a.out, exist_ok=True)
    t0 = R.NMC.now()
    truth = T29.truth_table()
    R.nmc_set(G['B'])
    jobs = [('pub', (c, s, src, p)) for c in R.CELLS for s, src, p in R.public_jobs(c)] + \
           [('nmc', (c, src, run)) for c in R.CELLS for src, run in R.nmc_runs(c)]
    for _, j in jobs:
        key = (j[0], j[2], j[1], 'E') if len(j) == 4 else (j[0], j[1], 'NMC', 'E')
        assert key in truth, key
    with Pool(a.procs) as pool:
        res = pool.map(run_any, jobs, chunksize=1)
    groups = {'public sites pooled (GDRBench without FGADR + DDR)': R.GDR5 + ['DDR'],
              **{f'site: {s}': [s] for s in R.SIX + ['DDR']}, 'NMC': ['NMC']}
    rows = []
    for cell in R.CELLS:
        mine = [r for r in res if r[0] == cell]
        for gname, sites in groups.items():
            sizes = SIZES_NMC if sites == ['NMC'] else SIZES_PUB
            for sc in SCORES:
                for n in sizes:
                    sel = [r for r in mine if r[1] in sites]
                    have = [r for r in sel if r[3][n] is not None]
                    left_out = sorted({r[1] for r in sel if r[3][n] is None})
                    rec = dict(cell=cell, group=gname, score=sc, size_images=n,
                               sites_included=';'.join(sorted({r[1] for r in have})), sites_left_out=';'.join(left_out),
                               n_models_sites=len(have))
                    if not have:
                        rows.append(dict(rec, note='left out: size larger than the adjustment side'))
                        continue
                    items = [(r[3][n][0][sc], truth[(cell, r[2], r[1], sc)], r[3][n][1]) for r in have]
                    tv = [it[1] for it in items]
                    rec.update(n_units=int(sum(len(it[0]) for it in items)), n_truth_order=int(np.nansum(tv)),
                               n_truth_reach=int(np.sum(np.array(tv) == 0)))
                    if sites == ['NMC']:
                        info = have[0][3][n][2]
                        rec.update(mean_images=info['mean_images'], mean_patients=info['mean_patients'])
                    for tag, flag in (('main', True), ('excl', False)):
                        out = agree(items, flag)
                        for k, v in out.items():
                            if tag == 'excl' and k == 'unjudgeable_rate':
                                continue
                            name = k if k == 'unjudgeable_rate' else f'{k}_{tag}'
                            lo, hi = R.ci(v[1:])
                            rec[name], rec[f'{name}_lo'], rec[f'{name}_hi'] = float(v[0]), lo, hi
                    rec['note'] = 'some sites left out (size larger than the adjustment side)' if left_out else ''
                    rows.append(rec)
    R.NMC.write_csv(os.path.join(a.out, 'unstratified_sampling.csv'), rows)
    json.dump(dict(start=t0, end=R.NMC.now(), prereg_sha256=PREREG_SHA, B=G['B'], synthetic=G['synthetic'],
                   script_sha256=R.NMC.sha(os.path.abspath(__file__)), n_jobs=len(jobs)),
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print('done', len(rows))


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        main()
