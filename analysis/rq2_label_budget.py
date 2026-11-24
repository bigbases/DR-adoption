"""label_amount task 1: how reliably a small evaluation sample predicts the full-image diagnosis (threshold vs order problem).
Pre-registered: results/label_amount/README_prereg_frozen.md. CPU only, saved scores only.

  $E python analysis/rq2_label_budget.py run [--procs 40]
  $E python analysis/rq2_label_budget.py synthetic --out <scratch> [--nboot 200]   (random scores)
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import csv
import json
import os
import sys
import warnings
import zlib
from multiprocessing import Pool

import numpy as np

import lib_review as R  # noqa: E402

OUT = f'{R.A}/label_amount'
PREREG_SHA = 'e51b85b0688214b3efeb58420e1d3451724364159834736ded31252e7d6a6b57'
SEED = 20261022
SIZES = ['k5', 'k10', 'k20', 'k50', 'k100', 'half']
KVAL = {'k5': 5, 'k10': 10, 'k20': 20, 'k50': 50, 'k100': 100, 'half': 0}   # half -> 0 in bootstrap seeds
NEW = ('k50', 'k100')
SCORES = ['E', 'P2']
N_IN = 200
DIAG_CORR = f'{R.A}/step1_diagnosis/correction_20261013/diag_site_corrected.csv'
DIAG_ORIG = f'{R.A}/step1_diagnosis/diag_site.csv'
SEEDS_DIAG = {'seed43': f'{R.A}/seeds/diag_s43/diag_site.csv', 'seed44': f'{R.A}/seeds/diag_s44/diag_site.csv'}
G = dict(B=2000, synthetic=False)


# ------------------------------------------------------------------ truth (step1_diagnosis task 1, full images)
def truth_table():
    """-> {(cell, source, target, score): 1 order problem / 0 reachable}."""
    out = {}

    def take(path, cell, bb, targets_ok):
        for r in csv.DictReader(open(path)):
            if (r['level'] == 'model' and r['metric'] == 'spec_at_sens85' and r['model_type'] == 'S2'
                    and r['backbone'] == bb and r['head'] == 'ce' and targets_ok(r)):
                v = float(r['estimate'])
                out[(cell, r['train_site_or_heldout'], r['target'], r['score'])] = np.nan if not np.isfinite(v) else float(v < 0.825)
    for cell in ('main', 'vit', 'retfound'):
        bb = R.CELLS[cell]['bb']
        take(DIAG_CORR, cell, bb, lambda r: r['target'] != 'NMC' and r['set'] == '-')
        take(DIAG_ORIG, cell, bb, lambda r: r['target'] == 'NMC' and r['set'] == 'main')
    for cell, p in SEEDS_DIAG.items():
        take(p, cell, 'resnet50', lambda r: (r['target'] != 'NMC' and r['set'] == '-') or
             (r['target'] == 'NMC' and r['set'] == 'main'))
    return out


# ------------------------------------------------------------------ per-unit judgement
def judge(score, pos, W):
    """W (N_IN, n) within-sample bootstrap counts -> (point 1/0/nan, lo, hi)."""
    n = len(score)
    if not (pos.any() and (~pos).any()):
        return np.nan, np.nan, np.nan
    pt = R.DIAG.spec85(score, pos, np.ones((1, n), int))[0]
    lo, hi = R.ci(R.DIAG.spec85(score, pos, W))
    return float(pt < 0.825), lo, hi


def boot_img(n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(r, minlength=n) for r in rng.integers(0, n, (N_IN, n))])


def boot_pat(pc, seed):
    up, inv = np.unique(pc, return_inverse=True)
    rng = np.random.default_rng(seed)
    cnt = np.stack([np.bincount(r, minlength=len(up)) for r in rng.integers(0, len(up), (N_IN, len(up)))])
    return cnt[:, inv]


def run_units(units, scores, pos):
    """units: list of (idx, W, capped) -> {score: (U, 4) [judge, lo, hi, capped]}."""
    out = {}
    for sc, v in scores.items():
        A = np.full((len(units), 4), np.nan)
        for ui, (idx, W, capped) in enumerate(units):
            A[ui, :3] = judge(v[idx], pos[idx], W)
            A[ui, 3] = capped
        out[sc] = A
    return out


def counts_mult(U, seed):
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones((1, U)), rng.multinomial(U, np.full(U, 1.0 / U), size=G['B'])]).astype(np.float64)


# ------------------------------------------------------------------ public job (one lodo model x target)
def public_units(z, meta, y, lab):
    code, di = meta['set_code'], meta['dom_idx']
    units = []
    if lab in NEW:
        k = KVAL[lab]
        for rep in range(meta['n_split']):
            cal_all = np.nonzero(z['cal_mask'][rep])[0]
            for dr in range(meta['n_draw']):
                rng = np.random.default_rng([SEED, 1, code, di, rep, k, dr])
                pick, capped = [], False
                for g in range(5):
                    pool = cal_all[y[cal_all] == g]
                    capped |= len(pool) < k
                    pick += list(rng.choice(pool, min(k, len(pool)), replace=False))
                units.append((rep, dr, np.sort(np.array(pick, int)), capped))
        counts = counts_mult(len(units), [SEED, 4, code, di, k])
    else:
        ls = R.PUB.lsets_of(meta)
        ul = R.PUB.units(meta, lab)
        for rep, li in ul:
            idx = R.PUB.labelled_items(z, meta, rep, li)
            capped = lab != 'half' and bool((np.bincount(y[idx], minlength=5) < KVAL[lab]).any())
            units.append((rep, ls[li][1], idx, capped))
        counts = R.PUB.unit_counts(len(ul), code, di, lab)[:G['B'] + 1]
    out = [(idx, boot_img(len(idx), [SEED, 3, code, di, rep, KVAL[lab], dr]), capped) for rep, dr, idx, capped in units]
    return out, counts


def public_job(args):
    cell, site, src, path = args
    d = R.load_public(path)
    z, meta, y, pos = d['z'], d['meta'], d['y'], d['pos']
    scores = {'E': d['E'], 'P2': d['P2']}
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(path.encode()))
        e = np.clip(y + rng.normal(0, 1.0 + 0.6 * (site in R.ORDER_SITES), len(y)), 0, 4)
        scores = {'E': e, 'P2': 1 / (1 + np.exp(-(e - 1.6) * 2))}
    res = {}
    for lab in SIZES:
        units, counts = public_units(z, meta, y, lab)
        res[lab] = (run_units(units, scores, pos), counts)
    return cell, site, src, res


# ------------------------------------------------------------------ NMC
_NEWN = {}


def nmc_new_units(lab):
    """k50 / k100 draws within each split's calibration side (patients per stage, one image each)."""
    if lab not in _NEWN:
        data, sd = R.nmc_set(G['B'])
        y, pats = sd['y'], sd['pats']
        k = KVAL[lab]
        units = []
        for u in sd['units']['half']:
            cal_pos = u['cal']
            for dr in range(R.NMCA.N_DRAW):
                rng = np.random.default_rng([SEED, 2, u['split'], k, dr])
                chosen, capped = [], False
                for st in (0, 1, 2):
                    pos_st = cal_pos[y[cal_pos] == st]
                    cand = sorted(set(pats[pos_st]))
                    capped |= len(cand) < k
                    for j in rng.permutation(len(cand))[:k]:
                        imgs = pos_st[pats[pos_st] == cand[j]]
                        chosen.append(imgs[rng.integers(len(imgs))])
                units.append(dict(split=u['split'], draw=dr, cal=np.array(sorted(chosen)), capped=capped))
        _NEWN[lab] = units
    return _NEWN[lab]


def nmc_units(lab):
    data, sd = R.nmc_set(G['B'])
    y, pc = sd['y'], sd['pc']
    if lab in NEW:
        U = nmc_new_units(lab)
        R_ = np.random.default_rng([SEED, 5, KVAL[lab]]).integers(0, len(U), (G['B'], len(U)))
        counts = R.counts_from_index(R_, len(U))
        units = [(u['cal'], u['capped'], u['split'], u['draw']) for u in U]
    else:
        U = sd['units'][lab]
        counts = R.counts_from_index(sd['R'][lab], len(U))
        units = [(u['cal'], lab != 'half' and bool((np.array([len(set(sd['pats'][u['cal']][y[u['cal']] == s]))
                                                               for s in (0, 1, 2)]) < KVAL[lab]).any()),
                  u['split'], u['draw']) for u in U]
    return [(idx, boot_pat(pc[idx], [SEED, 3, 9, 0, k, KVAL[lab], dr]), capped)
            for idx, capped, k, dr in units], counts


def nmc_job(args):
    cell, src, run = args
    data, sd = R.nmc_set(G['B'])
    y = sd['y']
    pos = y >= 2
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(run.encode()))
        e = np.clip(y + rng.normal(0, 1.4, len(y)), 0, 4)
        scores = {'E': e, 'P2': 1 / (1 + np.exp(-(e - 1.6) * 2))}
    else:
        d = R.load_nmc(cell, run)
        scores = {'E': d['E'], 'P2': d['P2']}
    res = {}
    for lab in SIZES:
        units, counts = nmc_units(lab)
        res[lab] = (run_units(units, scores, pos), counts)
    return cell, 'NMC', src, res


def run_any(job):
    return public_job(job[1]) if job[0] == 'pub' else nmc_job(job[1])


# ------------------------------------------------------------------ aggregation
def agree(items):
    """items: list of (A (U,4), truth, counts (B+1,U)) -> dict of (B+1,) arrays + point-only extras."""
    tot = {k: 0.0 for k in ('oo', 'or', 'ro', 'rr', 'bd', 'n')}
    widths, cap, nun, nu = [], 0, 0, 0
    for A, tr, c in items:
        j, lo, hi = A[:, 0], A[:, 1], A[:, 2]
        ok = np.isfinite(j)
        nu += len(j)
        nun += int((~ok).sum())
        cap += int(np.nansum(A[:, 3]))
        if not np.isfinite(tr):
            continue
        jo, jr = (ok & (j == 1)).astype(float), (ok & (j == 0)).astype(float)
        bd = (ok & np.isfinite(lo) & (lo <= 0.825) & (hi >= 0.825)).astype(float)
        t = float(tr)
        tot['oo'] = tot['oo'] + (c * jo * t).sum(1)           # judged order, truth order
        tot['ro'] = tot['ro'] + (c * jr * t).sum(1)           # judged reachable, truth order
        tot['or'] = tot['or'] + (c * jo * (1 - t)).sum(1)     # judged order, truth reachable
        tot['rr'] = tot['rr'] + (c * jr * (1 - t)).sum(1)
        tot['bd'] = tot['bd'] + (c * bd).sum(1)
        tot['n'] = tot['n'] + (c * ok).sum(1)
        widths += list((hi - lo)[ok & np.isfinite(lo)])
    with np.errstate(invalid='ignore', divide='ignore'):
        sens = tot['oo'] / (tot['oo'] + tot['ro'])
        spec = tot['rr'] / (tot['rr'] + tot['or'])
        out = dict(agree_sens=sens, agree_spec=spec, agree_bacc=(sens + spec) / 2,
                   boundary_rate=tot['bd'] / tot['n'],
                   base_order=(tot['oo'] + tot['ro']) / tot['n'])
    ext = dict(median_ci_width=float(np.median(widths)) if widths else np.nan, n_units=nu, n_unjudgeable=nun,
               n_units_capped=cap)
    return out, ext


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
        lock = os.path.join(OUT, 'ran_task1.json')
        assert not os.path.exists(lock)
        json.dump(dict(start=R.NMC.now(), prereg_sha256=PREREG_SHA), open(lock, 'w'))
    os.makedirs(a.out, exist_ok=True)
    t0 = R.NMC.now()
    truth = truth_table()
    R.nmc_set(G['B'])
    jobs = [('pub', (c, s, src, p)) for c in R.CELLS for s, src, p in R.public_jobs(c)] + \
           [('nmc', (c, src, run)) for c in R.CELLS for src, run in R.nmc_runs(c)]
    for _, j in jobs:                                           # every model x target has a truth value
        key = (j[0], j[2], j[1], 'E') if len(j) == 4 else (j[0], j[1], 'NMC', 'E')
        assert key in truth, key
    with Pool(a.procs) as pool:
        res = pool.map(run_any, jobs, chunksize=1)
    groups = {'public sites pooled (GDRBench without FGADR + DDR)': R.GDR5 + ['DDR'], 'GDRBench (without FGADR)': R.GDR5,
              **{f'site: {s}': [s] for s in R.SIX + ['DDR']}, 'NMC': ['NMC']}
    rows = []
    for cell in R.CELLS:
        mine = [r for r in res if r[0] == cell]
        for gname, sites in groups.items():
            for sc in SCORES:
                prev_ok = None
                for lab in SIZES:
                    items, tvals = [], []
                    for _, site, src, out in mine:
                        if site in sites:
                            tr = truth[(cell, src, site, sc)]
                            A, c = out[lab][0][sc], out[lab][1]
                            items.append((A, tr, c))
                            tvals.append(tr)
                    reps, ext = agree(items)
                    base = float(reps['base_order'][0])
                    skew = bool(np.isfinite(base) and max(base, 1 - base) >= 0.9)
                    rec = dict(cell=cell, group=gname, score=sc, size=lab, n_models_targets=len(items),
                               n_truth_order=int(np.nansum(tvals)), n_truth_reach=int(np.sum(np.array(tvals) == 0)),
                               base_order_unitweighted=base, base_skew=skew, **ext)
                    for m, r_ in reps.items():
                        if m == 'base_order':
                            continue
                        lo, hi = R.ci(r_[1:])
                        rec[m] = float(r_[0])
                        rec[f'{m}_lo'], rec[f'{m}_hi'] = lo, hi
                    lo = rec['agree_bacc_lo']
                    if skew:
                        v1 = 'withheld (skewed base rate)'
                    elif not np.isfinite(lo):
                        v1 = 'not estimable'
                    else:
                        v1 = 'diagnosable in advance' if lo > 0.5 else 'not diagnosable in advance'
                    rec['verdict_predictable'] = v1
                    rec['lo_ge_0.8'] = bool(np.isfinite(lo) and lo >= 0.8)
                    rows.append(rec)
    # practical size per (cell, group, score)
    for cell in R.CELLS:
        for gname in groups:
            for sc in SCORES:
                rr = [r for r in rows if r['cell'] == cell and r['group'] == gname and r['score'] == sc]
                ok = [r['size'] for r in rr if r['lo_ge_0.8'] and not r['base_skew']]
                prac = ok[0] if ok else ('withheld (skewed base rate)' if all(r['base_skew'] for r in rr) else 'none in the evaluated range')
                for r in rr:
                    r['practical_size'] = prac
    R.NMC.write_csv(os.path.join(a.out, 'task1_curve.csv'), rows)
    json.dump(dict(start=t0, end=R.NMC.now(), prereg_sha256=PREREG_SHA, B=G['B'], synthetic=G['synthetic'],
                   script_sha256=R.NMC.sha(os.path.abspath(__file__)), n_jobs=len(jobs)),
              open(os.path.join(a.out, 'manifest_task1.json'), 'w'), indent=1)
    print('done', len(rows))


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        main()
