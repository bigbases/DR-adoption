"""reach_vs_recal: ReachCheck vs "recalibrate at once, then check" on the same labelled images.
Plan: sha256 in preregistration/reach_vs_recal/prereg_record.json (plan not distributed). CPU only, saved scores only;
rq1_target_attainment / rq2_label_budget / lib_review functions unchanged.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq2_reach_vs_recal.py run [--procs 40]
  ... synthetic --out <scratch> [--nboot 200]   (random scores, results discarded)

Labels = the units of label_amount task 1 (k5, k10, k20, k50, k100, half), rebuilt with the same code and seeds and
checked against rq2_label_budget (repro check). Per unit:
  RC_T0 / RC_T1  stratified random halves A/B of the labels; referral threshold on P(y>=2) set on A by T0 / T1
                 (target_attainment), "reachable" if on B sensitivity > 0.85 and specificity > 0.825.
  RCK_cat        ReachCheck on all labels: reachable if the locked rule meets the target or Spec85(s) >= 0.825.
  RCK_two        reachable if the locked rule meets the target or Spec85(s) >= 0.825 or Spec85(P2) >= 0.825.
  Any undefined quantity (a class missing) makes the reachable condition false.
Truth: Spec85 on the evaluation side of the same split (images not in the labels), P(y>=2) (main) and s.
Metric: proportion of units judged as the truth, unit resampling 2,000 (label_amount counts).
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
import rq1_target_attainment as T28  # noqa: E402
import rq2_label_budget as T29  # noqa: E402

OUT = f'{R.A}/reach_vs_recal'
PREREG_SHA = '7c15787260aba441abc5efbf5fc5910d04a70623f9a05d614f3b6783a20cc7ac'
SEED, SC = 20261219, 37
SIZES = T29.SIZES
KVAL = T29.KVAL
METHODS = ['RC_T0', 'RC_T1', 'RCK_cat', 'RCK_two']
DIFFS = [('RCK_cat', 'RC_T0'), ('RCK_cat', 'RC_T1'), ('RCK_two', 'RC_T0'), ('RCK_two', 'RC_T1')]
TRUTHS = ['P2', 'E']
G = dict(B=2000, synthetic=False)


# ------------------------------------------------------------------ helpers
def sens_spec(refer, pos):
    with np.errstate(invalid='ignore', divide='ignore'):
        se = refer[pos].mean() if pos.any() else np.nan
        sp = (~refer[~pos]).mean() if (~pos).any() else np.nan
    return se, sp


def meets(se, sp):
    return bool(np.isfinite(se) and np.isfinite(sp) and se > 0.85 and sp > 0.825)


def spec85(score, pos):
    if not (pos.any() and (~pos).any()):
        return np.nan
    return float(R.DIAG.spec85(score, pos, np.ones((1, len(score)), int))[0])


def ge(v):
    return bool(np.isfinite(v) and v >= 0.825)


def halves_img(yL, seed):
    """Stratified by grade: in each grade a random half (odd count: the extra image to A or B at random)."""
    rng = np.random.default_rng(seed)
    A = np.zeros(len(yL), bool)
    for g in np.unique(yL):
        ix = np.nonzero(yL == g)[0]
        ix = ix[rng.permutation(len(ix))]
        nA = len(ix) // 2 + (int(rng.integers(2)) if len(ix) % 2 else 0)
        A[ix[:nA]] = True
    return A


def halves_pat(yL, pL, seed):
    """Patients stratified by their highest stage in the labels; all images of a patient go to one half."""
    rng = np.random.default_rng(seed)
    pmax = {}
    for p, st in zip(pL, yL):
        pmax[p] = max(pmax.get(p, -1), st)
    inA = set()
    for st in (0, 1, 2):
        mem = sorted(p for p in pmax if pmax[p] == st)
        perm = rng.permutation(len(mem))
        nA = len(mem) // 2 + (int(rng.integers(2)) if len(mem) % 2 else 0)
        inA |= {mem[j] for j in perm[:nA]}
    return np.array([p in inA for p in pL])


def judge_unit(L, A, sc, pos, refer0):
    """-> dict method -> 1 reachable / 0 not, plus flags."""
    P2, E = sc['P2'], sc['E']
    a, b = L[A], L[~A]
    out, fl = {}, {}
    th0 = T28.thr_frac(P2[a], pos[a], 85)
    th1, all1 = T28.thr_t1(P2[a], pos[a])
    fl['t1_refer_all'] = int(all1)
    fl['halfB_undefined'] = int(not (pos[b].any() and (~pos[b]).any()))
    for name, th in (('RC_T0', th0), ('RC_T1', th1)):
        out[name] = int(meets(*sens_spec(P2[b] >= th, pos[b])))
    met = meets(*sens_spec(refer0[L], pos[L]))
    sE, sP = spec85(E[L], pos[L]), spec85(P2[L], pos[L])
    fl['labels_undefined'] = int(not np.isfinite(sE))
    fl['target_met'] = int(met)
    out['RCK_cat'] = int(met or ge(sE))
    out['RCK_two'] = int(met or ge(sE) or ge(sP))
    return out, fl


def truth_of(ev, sc, pos):
    return {t: (int(ge(spec85(sc[t][ev], pos[ev]))), spec85(sc[t][ev], pos[ev])) for t in TRUTHS}


def unit_arrays(units, sc, pos, refer0, eval_of):
    """units: list of (key, L, A) -> {('j', m): (U,), ('t', truth): (U,), flags}."""
    U = len(units)
    J = {m: np.zeros(U) for m in METHODS}
    T = {t: np.zeros(U) for t in TRUTHS}
    F = {f: np.zeros(U) for f in ('t1_refer_all', 'halfB_undefined', 'labels_undefined', 'target_met')}
    cache = {}
    for ui, (key, L, A) in enumerate(units):
        if key not in cache:
            cache[key] = truth_of(eval_of(key), sc, pos)
        for t in TRUTHS:
            T[t][ui] = cache[key][t][0]
        out, fl = judge_unit(L, A, sc, pos, refer0)
        for m in METHODS:
            J[m][ui] = out[m]
        for f in F:
            F[f][ui] = fl[f]
    return J, T, F


def synth(y, key, order_site):
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    e = np.clip(y + rng.normal(0, 1.0 + 0.6 * order_site, len(y)), 0, 4)
    return {'E': e, 'P2': 1 / (1 + np.exp(-(e - 1.6) * 2))}, np.rint(e) >= 2


# ------------------------------------------------------------------ public
def public_label_units(z, meta, y, lab):
    """Same units, order and counts as rq2_label_budget.public_units (without its within-unit bootstrap)."""
    code, di = meta['set_code'], meta['dom_idx']
    out = []
    if lab in T29.NEW:
        k = KVAL[lab]
        for rep in range(meta['n_split']):
            cal_all = np.nonzero(z['cal_mask'][rep])[0]
            for dr in range(meta['n_draw']):
                rng = np.random.default_rng([T29.SEED, 1, code, di, rep, k, dr])
                pick, capped = [], False
                for g in range(5):
                    pool = cal_all[y[cal_all] == g]
                    capped |= len(pool) < k
                    pick += list(rng.choice(pool, min(k, len(pool)), replace=False))
                out.append((rep, dr, np.sort(np.array(pick, int)), capped))
        counts = T29.counts_mult(len(out), [T29.SEED, 4, code, di, k])
    else:
        ls = R.PUB.lsets_of(meta)
        for rep, li in R.PUB.units(meta, lab):
            idx = R.PUB.labelled_items(z, meta, rep, li)
            capped = lab != 'half' and bool((np.bincount(y[idx], minlength=5) < KVAL[lab]).any())
            out.append((rep, ls[li][1], idx, capped))
        counts = R.PUB.unit_counts(len(out), code, di, lab)[:G['B'] + 1]
    return out, counts


def public_job(args):
    cell, site, src, path = args
    d = R.load_public(path)
    z, meta, y, pos = d['z'], d['meta'], d['y'], d['pos']
    sc, refer0 = {'E': d['E'], 'P2': d['P2']}, d['refer0']
    if G['synthetic']:
        sc, refer0 = synth(y, path, site in R.ORDER_SITES)
    code, di = meta['set_code'], meta['dom_idx']
    res, rep_mism = {}, 0
    for lab in SIZES:
        lu, counts = public_label_units(z, meta, y, lab)
        ref, ref_counts = T29.public_units(z, meta, y, lab)                     # repro check
        rep_mism += int(len(ref) != len(lu) or any(not np.array_equal(a[0], b[2]) or bool(a[2]) != bool(b[3])
                                                   for a, b in zip(ref, lu)) or not np.array_equal(ref_counts, counts))
        units = [(rep, L, halves_img(y[L], [SEED, SC, 1, code, di, rep, KVAL[lab], dr])) for rep, dr, L, _ in lu]
        J, T, F = unit_arrays(units, sc, pos, refer0, lambda rep: z['eval_mask'][rep])
        F['capped'] = np.array([c for *_, c in lu], float)
        res[lab] = (J, T, F, counts)
    return cell, site, src, res, rep_mism


# ------------------------------------------------------------------ NMC
def nmc_label_units(lab):
    data, sd = R.nmc_set(G['B'])
    y = sd['y']
    if lab in T29.NEW:
        U = T29.nmc_new_units(lab)
        R_ = np.random.default_rng([T29.SEED, 5, KVAL[lab]]).integers(0, len(U), (G['B'], len(U)))
        counts = R.counts_from_index(R_, len(U))
        lu = [(u['split'], u['draw'], u['cal'], u['capped']) for u in U]
    else:
        U = sd['units'][lab]
        counts = R.counts_from_index(sd['R'][lab], len(U))
        lu = [(u['split'], u['draw'], u['cal'],
               lab != 'half' and bool((np.array([len(set(sd['pats'][u['cal']][y[u['cal']] == s])) for s in (0, 1, 2)])
                                       < KVAL[lab]).any())) for u in U]
    return lu, counts


def nmc_job(args):
    cell, src, run = args
    data, sd = R.nmc_set(G['B'])
    y, pats = sd['y'], sd['pats']
    pos = y >= 2
    if G['synthetic']:
        sc, refer0 = synth(y, run, True)
    else:
        d = R.load_nmc(cell, run)
        sc, refer0 = {'E': d['E'], 'P2': d['P2']}, d['refer0']
    ev_of = {u['split']: u['ev'] for u in sd['units']['half']}
    res, rep_mism = {}, 0
    for lab in SIZES:
        lu, counts = nmc_label_units(lab)
        ref, ref_counts = T29.nmc_units(lab)                                    # repro check
        rep_mism += int(len(ref) != len(lu) or any(not np.array_equal(a[0], b[2]) or bool(a[2]) != bool(b[3])
                                                   for a, b in zip(ref, lu)) or not np.array_equal(ref_counts, counts))
        units = [(sp, L, halves_pat(y[L], pats[L], [SEED, SC, 2, sp, KVAL[lab], dr])) for sp, dr, L, _ in lu]
        J, T, F = unit_arrays(units, sc, pos, refer0, lambda sp: ev_of[sp])
        F['capped'] = np.array([c for *_, c in lu], float)
        res[lab] = (J, T, F, counts)
    return cell, 'NMC', src, res, rep_mism


def run_any(job):
    return public_job(job[1]) if job[0] == 'pub' else nmc_job(job[1])


# ------------------------------------------------------------------ aggregation
def rate(items):
    """items: list of (value (U,), weight mask (U,), counts (B+1, U)) -> (B+1,) count-weighted mean."""
    num = sum((c * (v * w)).sum(1) for v, w, c in items)
    den = sum((c * w).sum(1) for v, w, c in items)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def summarise(reps):
    lo, hi = R.ci(reps[1:])
    return float(reps[0]), lo, hi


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
    T29.G['B'] = G['B']
    os.makedirs(a.out, exist_ok=True)
    t0 = R.NMC.now()
    R.nmc_set(G['B'])
    jobs = [('pub', (c, s, src, p)) for c in R.CELLS for s, src, p in R.public_jobs(c)] + \
           [('nmc', (c, src, run)) for c in R.CELLS for src, run in R.nmc_runs(c)]
    with Pool(a.procs) as pool:
        res = pool.map(run_any, jobs, chunksize=1)
    repro = sum(r[4] for r in res)
    groups = {'public sites pooled (GDRBench without FGADR + DDR)': R.GDR5 + ['DDR'],
              **{f'site: {s}': [s] for s in R.SIX + ['DDR']}, 'NMC': ['NMC']}
    rows = []
    for cell in R.CELLS:
        mine = [r for r in res if r[0] == cell]
        for gname, sites in groups.items():
            for lab in SIZES:
                outs = [r[3][lab] for r in mine if r[1] in sites]
                n_units = sum(len(o[3][0]) for o in outs)
                F = {f: int(sum(o[2][f].sum() for o in outs)) for f in outs[0][2]}
                for t in TRUTHS:
                    n_reach = int(sum(o[1][t].sum() for o in outs))
                    base = dict(cell=cell, group=gname, size=lab, truth_score=t, n_models_sites=len(outs),
                                n_units=n_units, n_truth_reachable=n_reach, n_truth_unreachable=n_units - n_reach,
                                n_capped_units=F['capped'], n_target_met_units=F['target_met'],
                                n_labels_undefined_units=F['labels_undefined'],
                                n_halfB_undefined_units=F['halfB_undefined'], n_t1_refer_all_units=F['t1_refer_all'])
                    corr = {m: [((o[0][m] == o[1][t]).astype(float), o[3]) for o in outs] for m in METHODS}
                    for m in METHODS:
                        rec = dict(base, method=m, n_judged_reachable=int(sum(o[0][m].sum() for o in outs)))
                        ones = [(v, np.ones_like(v), c) for v, c in corr[m]]
                        rec['accuracy'], rec['accuracy_lo'], rec['accuracy_hi'] = summarise(rate(ones))
                        for tag, sel in (('truth_reachable', 1), ('truth_unreachable', 0)):
                            it = [(v, (o[1][t] == sel).astype(float), c) for (v, c), o in zip(corr[m], outs)]
                            rec[f'correct_{tag}'], rec[f'correct_{tag}_lo'], rec[f'correct_{tag}_hi'] = \
                                summarise(rate(it))
                        rows.append(rec)
                    for m1, m0 in DIFFS:
                        d = rate([(v, np.ones_like(v), c) for v, c in corr[m1]]) - \
                            rate([(v, np.ones_like(v), c) for v, c in corr[m0]])
                        rec = dict(base, method=f'{m1}-{m0}')
                        rec['accuracy'], rec['accuracy_lo'], rec['accuracy_hi'] = summarise(d)
                        rows.append(rec)
    R.NMC.write_csv(os.path.join(a.out, 'reach_vs_recal.csv'), rows)
    R.NMC.write_csv(os.path.join(a.out, 'repro_checks.csv'),
                    [dict(check='units and unit counts identical to rq2_label_budget (jobs x sizes)', n_checked=len(jobs) * len(SIZES),
                          n_mismatch=repro)])
    json.dump(dict(start=t0, end=R.NMC.now(), prereg_sha256=PREREG_SHA, B=G['B'], synthetic=G['synthetic'],
                   script_sha256=R.NMC.sha(os.path.abspath(__file__)), n_jobs=len(jobs), repro_mismatch=repro),
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print('done', len(rows), 'repro mismatches', repro)


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        main()
