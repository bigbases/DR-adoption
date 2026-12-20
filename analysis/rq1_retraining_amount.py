"""label_amount task 2: last-layer retraining data curve (N = 100, 200, 400, 795 nested in the lastlayer N draw) + RLDR upper reference.
Pre-registered: results/label_amount/README_prereg_frozen.md. CPU only, saved features only, lastlayer_pilot/lastlayer functions unchanged.

  $E python analysis/rq1_retraining_amount.py run [--procs 40]
  $E python analysis/rq1_retraining_amount.py synthetic --out <scratch> [--nboot 200]   (random features)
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

PROJ = PROJ_ROOT
import rq1_lastlayer as LL  # noqa: E402
import lib_refstd as REF  # noqa: E402

OUT = f'{R.A}/label_amount'
PREREG_SHA = 'e51b85b0688214b3efeb58420e1d3451724364159834736ded31252e7d6a6b57'
SEED = 20261022
S24 = LL.SEED
NS = [100, 200, 400, 795]
LX = np.log2(NS)
BBS = ['resnet50', 'vit', 'retfound']
METRICS = ['spec85', 'auc', 'sens', 'spec', 'success']
G = dict(B=2000, synthetic=False)


def largest_rem(share, n):
    k = np.floor(share * n).astype(int)
    k[np.argsort(-(share * n - k), kind='mergesort')[:n - k.sum()]] += 1
    return k


def nest_public(y, cal, rng):
    """-> {N: idx} nested subsets of the lastlayer N draw (grade shares of that draw, largest remainder)."""
    g = y[cal]
    order = {c: cal[g == c][rng.permutation(int((g == c).sum()))] for c in range(5)}
    share = np.bincount(g, minlength=5) / len(cal)
    out = {}
    for N in NS:
        if N >= len(cal):
            out[N] = cal
            continue
        k = largest_rem(share, N)
        out[N] = np.sort(np.concatenate([order[c][:k[c]] for c in range(5)]))
    return out


def nest_nmc(y, pats, cal, rng):
    pp = pats[cal]
    pmax, nimg = {}, {}
    for p, s in zip(pp, y[cal]):
        pmax[p] = max(pmax.get(p, -1), s)
        nimg[p] = nimg.get(p, 0) + 1
    perms = {}
    for s in (0, 1, 2):
        members = sorted(p for p in pmax if pmax[p] == s)
        perms[s] = [members[j] for j in rng.permutation(len(members))]
    out = {}
    for N in NS:
        if N == 795:
            out[N] = cal
            continue
        chosen = []
        for s in (0, 1, 2):
            target = N * sum(nimg[p] for p in perms[s]) / len(cal)
            cur = 0
            for p in perms[s]:
                if abs(cur + nimg[p] - target) < abs(cur - target):
                    chosen.append(p)
                    cur += nimg[p]
        out[N] = cal[np.isin(pp, chosen)]
    return out


def fit_eval(X, y, w, folds, nf, ev, We, pos):
    tu = R.LLP.train_unit('lr', X, y, w, folds, nf)
    if tu is None:
        return None, dict(C='', nf=nf, nonconv='')
    scorer, thr, C, nfail = tu
    sev = scorer(ev)
    rr = R.LLP.eval_rows(We, sev, pos, sev >= thr)
    return rr, dict(C=C, nf=nf, nonconv=nfail)


def put(acc, N, rr, ui, U):
    for m in METRICS:
        a = acc.setdefault((N, m), np.full((G['B'] + 1, U), np.nan))
        if rr is not None:
            a[:, ui] = rr[m]


# ------------------------------------------------------------------ public (RLDR, APTOS, DDR)
def public_job(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    s, bb, hd, src, t = meta['job']
    y = z['y'].astype(int)
    pos = y >= 2
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(path.encode()))
        X = rng.normal(0, 1, (len(y), 32))
        X[:, 0] += y * 0.8
    else:
        cfg, jd = LL.jd_of(meta['job'])
        d, _ = R.PUB.load(cfg, jd)
        keep = d['keep']
        X = np.asarray(d['X'], np.float64)[keep]
        assert np.array_equal(np.asarray(d['y'])[keep], y)
    groups = R.LLP.ddr_groups(R.PUB.ddr_set('DDR')[0]) if t == 'DDR' else np.arange(len(y))
    W = R.PUB.img_weights(meta)[:G['B'] + 1]
    code, di = meta['set_code'], meta['dom_idx']
    units, nrec = [], []
    for rep in range(meta['n_split']):
        cal_all = np.nonzero(z['cal_mask'][rep])[0]
        for dr in range(LL.N_DRAW_N):
            cal, short = LL.n_draw_public(y, cal_all, np.random.default_rng([S24, 1, code, di, rep, dr]))
            units.append((rep, dr, nest_public(y, cal, np.random.default_rng([SEED, 6, code, di, rep, dr]))))
    rng = np.random.default_rng([S24, 5, code, di])
    U = len(units)
    counts = np.vstack([np.ones((1, U)), rng.multinomial(U, np.full(U, 1 / U), size=G['B'])]).astype(float)
    acc = {}
    for ui, (rep, dr, sub) in enumerate(units):
        ev = z['eval_mask'][rep]
        for N in NS:
            cal = sub[N]
            fs = [S24, 3, code, di, rep, 1, dr] if N == 795 else [SEED, 8, code, di, rep, dr, N]
            folds, nf = R.LLP.folds_patients(fs, y[cal], groups[cal])
            rr, info = fit_eval(X[cal], y[cal], np.ones(len(cal)), folds, nf, X[ev], W[:, ev], pos[ev])
            put(acc, N, rr, ui, U)
            nrec.append(dict(split=rep, draw=dr, N=N, n_images=len(cal), n_patients='', **info))
    res = {k: R.LLP.reduce(M, counts) for k, M in acc.items()}
    return dict(backbone=bb, source=src, target=t), res, nrec


# ------------------------------------------------------------------ NMC (lodo + all6)
def nmc_job(mi):
    m = R.NMCA.model_list()[mi]
    data, sd = R.nmc_set(G['B'])
    ix = sd['idx']
    y, pats = sd['y'], sd['pats']
    pos = y >= 2
    if G['synthetic']:
        rng = np.random.default_rng(zlib.crc32(m['run'].encode()))
        X = rng.normal(0, 1, (len(ix), 32))
        X[:, 0] += y * 0.8
    else:
        zf = np.load(os.path.join(R.LLP.backbones, m['run'], 'NMC.npz'))
        assert np.array_equal(zf['image_id'], data['image_id'])
        X = zf['feats'][ix].astype(np.float64)
    W2 = sd['W2']
    half = {u['split']: u for u in sd['units']['half']}
    units, nrec = [], []
    for k in range(R.NMCA.N_SPLIT):
        for dr in range(LL.N_DRAW_N):
            cal, _ = LL.n_draw_nmc(y, pats, half[k]['cal'], np.random.default_rng([S24, 2, k, dr]))
            units.append((k, dr, nest_nmc(y, pats, cal, np.random.default_rng([SEED, 7, k, dr])), half[k]['ev']))
    U = len(units)
    counts = R.LLP.S2A_counts(np.random.default_rng([S24, 6]).integers(0, U, (G['B'], U)), U)
    acc = {}
    for ui, (k, dr, sub, ev) in enumerate(units):
        for N in NS:
            cal = sub[N]
            cnt = {}
            for p in pats[cal]:
                cnt[p] = cnt.get(p, 0) + 1
            w = np.array([1.0 / cnt[p] for p in pats[cal]])
            fs = [S24, 4, k, dr] if N == 795 else [SEED, 9, k, dr, N]
            folds, nf = R.LLP.folds_patients(fs, y[cal], pats[cal])
            rr, info = fit_eval(X[cal], y[cal], w, folds, nf, X[ev], W2[:, ev], pos[ev])
            put(acc, N, rr, ui, U)
            nrec.append(dict(split=k, draw=dr, N=N, n_images=len(cal), n_patients=len(cnt), **info))
    res = {kk: R.LLP.reduce(M, counts) for kk, M in acc.items()}
    return dict(backbone=m['backbone'], source=m['source'] if m['setting'] == 'S2' else 'all6', target='NMC'), res, nrec


def run_any(job):
    return nmc_job(job[1]) if job[0] == 'nmc' else public_job(job[1])


def jobs_all():
    pi = R.CELLS['main']['pi']
    jobs = []
    for bb in BBS:
        jobs += [('pub', os.path.join(pi, f'S2__{bb}__ce__lodo-{t}__{t}.npz')) for t in ('RLDR', 'APTOS')]
        jobs += [('pub', os.path.join(pi, f'S2__{bb}__ce__lodo-{t}__DDR.npz')) for t in R.SIX]
    for mi, m in enumerate(R.NMCA.model_list()):
        if m['head'] == 'ce' and m['setting'] in ('S2', 'S3'):
            jobs.append(('nmc', mi))
    return jobs


# ------------------------------------------------------------------ RLDR upper reference (descriptive)
def reference_rows():
    rows = []
    pi = R.CELLS['main']['pi']
    for bb in BBS:
        z = np.load(os.path.join(pi, f'S3__{bb}__ce__all6__RLDR.npz'))
        meta = json.loads(str(z['meta']))
        assert meta['set'] == 'crossval'
        y = z['y'].astype(int)
        v = R.DIAG.spec85(z['score_E'].astype(np.float64), y >= 2, R.PUB.img_weights(meta)[:G['B'] + 1])
        lo, hi = R.ci(v[1:])
        rows.append(dict(reference='(a) pooled all6 (trained with RLDR)', backbone=bb, head='ce', images='RLDR crossval',
                         n_images=len(y), spec85=float(v[0]), lo=lo, hi=hi, ci_type='per_image_lesion image bootstrap'))
    paths, ys, split = REF.domain_table('RLDR')
    cv = split == 'crossval'
    n = int(cv.sum())
    Wb = np.vstack([np.ones((1, n), int)] + [np.bincount(r, minlength=n)[None, :] for r in
                                            np.random.default_rng([SEED, 10]).integers(0, n, (G['B'], n))])
    for hd, date in (('ce', '20260911'), ('coral', '20260821')):
        for bb in BBS:
            run = f'{date}_ERM_{hd}_{bb}_single-RLDR'
            f = np.load(os.path.join(REF.SSD, 'runs', run, 'all_domains.npz'))
            names = [str(x) for x in f['domain_names']]
            msk = f['domains'] == names.index('RLDR')
            assert np.array_equal(f['labels'][msk].astype(int), ys)
            E = REF.expected_grade(f['logits'][msk], hd)[cv]
            v = R.DIAG.spec85(E, ys[cv] >= 2, Wb)
            lo, hi = R.ci(v[1:])
            rows.append(dict(reference='(b) RLDR single-source', backbone=bb, head=hd, images='RLDR crossval',
                             n_images=n, spec85=float(v[0]), lo=lo, hi=hi, ci_type='image bootstrap [20261022,10]'))
    return rows


# ------------------------------------------------------------------ output
def slope(V):
    """V (4, B+1) -> (B+1,) least-squares slope per log2 N."""
    x = LX - LX.mean()
    return (x[:, None] * (V - V.mean(0))).sum(0) / (x ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--procs', type=int, default=40)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--nboot', type=int, default=2000)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    R.check_env()
    R.prereg_ok(OUT, PREREG_SHA)
    if a.stage == 'synthetic':
        assert not a.out.startswith(R.A)
        G.update(synthetic=True, B=a.nboot)
    else:
        assert a.out == OUT and a.nboot == 2000 and a.limit == 0
        lock = os.path.join(OUT, 'ran_task2.json')
        assert not os.path.exists(lock)
        json.dump(dict(start=R.NMC.now(), prereg_sha256=PREREG_SHA), open(lock, 'w'))
    R.LLP.G['B'] = G['B']
    os.makedirs(a.out, exist_ok=True)
    t0 = R.NMC.now()
    R.nmc_set(G['B'])
    jobs = jobs_all()
    if a.limit:
        jobs = [j for j in jobs if j[0] == 'pub'][:a.limit] + [j for j in jobs if j[0] == 'nmc'][:a.limit]
    with Pool(a.procs) as pool:
        res = pool.map(run_any, jobs, chunksize=1)
    rows, nrows = [], []
    for m, _, nrec in res:
        nrows += [dict(**m, **r) for r in nrec]
    tg = {'RLDR': lambda m: m['target'] == 'RLDR', 'APTOS (control)': lambda m: m['target'] == 'APTOS',
          'DDR (lodo mean of 6)': lambda m: m['target'] == 'DDR',
          'NMC (lodo mean of 6)': lambda m: m['target'] == 'NMC' and m['source'] != 'all6',
          'NMC (pooled all6)': lambda m: m['target'] == 'NMC' and m['source'] == 'all6'}
    for bb in BBS:
        for gname, f in tg.items():
            mods = [r for r in res if r[0]['backbone'] == bb and f(r[0])]
            if not mods:
                continue
            for metric in METRICS:
                V = []
                for N in NS:
                    pts = [r[1][(N, metric)][0] for r in mods]
                    reps = np.nanmean(np.stack([r[1][(N, metric)][1] for r in mods]), 0)
                    V.append(np.r_[np.nanmean(pts), reps])
                    lo, hi = R.ci(reps)
                    v795 = ''
                    if metric == 'spec85' and N == 795:
                        v795 = 'target reachable' if lo >= 0.825 else 'target not reachable'
                    rows.append(dict(backbone=bb, target=gname, n_models=len(mods), metric=metric, N=N,
                                     estimate=float(V[-1][0]), lo=lo, hi=hi, verdict=v795))
                if metric == 'spec85':
                    sl = slope(np.stack(V))
                    lo, hi = R.ci(sl[1:])
                    rows.append(dict(backbone=bb, target=gname, n_models=len(mods), metric='spec85_slope_per_log2N',
                                     N='100-795', estimate=float(sl[0]), lo=lo, hi=hi,
                                     verdict='improves with more data' if lo > 0 else 'trend unclear'))
    R.NMC.write_csv(os.path.join(a.out, 'task2_curve.csv'), rows)
    R.NMC.write_csv(os.path.join(a.out, 'task2_draws.csv'), nrows)
    R.NMC.write_csv(os.path.join(a.out, 'task2_reference.csv'), reference_rows() if not G['synthetic'] else [])
    json.dump(dict(start=t0, end=R.NMC.now(), prereg_sha256=PREREG_SHA, B=G['B'], synthetic=G['synthetic'],
                   script_sha256=R.NMC.sha(os.path.abspath(__file__)), n_jobs=len(jobs)),
              open(os.path.join(a.out, 'manifest_task2.json'), 'w'), indent=1)
    print('done', len(rows))


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        main()
