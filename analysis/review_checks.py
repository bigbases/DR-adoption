"""review_checks: further analyses (C1 NMC patient-level Step 1, C3 Spec85 interval coverage and BCa,
C4 site- and site-model-pair resampling of the label-amount agreement, C5 NMC referable images without microaneurysms).
Plan: sha256 in preregistration/review_checks/prereg_record.json (plan not distributed). CPU only, saved scores only;
step1_diagnosis / rq2_label_budget / lib_review functions unchanged.

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/review_checks.py run [--procs 40]
  ... synthetic --out <scratch> [--nboot 200 --sim_reps 20]   (random scores, results discarded)
  ... jacktest      (analytic vs brute-force jackknife, random data)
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
from scipy.stats import norm

import lib_review as R  # noqa: E402
import rq2_label_budget as T29  # noqa: E402

OUT = f'{R.A}/review_checks'
PREREG_SHA = '72aba53435bb1248b60e6c0dc2acbf68a98405b725b471e6f0d3fd73802796e0'
SCORES = ['E', 'P2']
SEED = 20261130
G = dict(B=2000, synthetic=False, sim_reps=500)
ALL6_RUN = {'main': '20260909_GDRNet_ce_resnet50_all6', 'vit': '20260930_GDRNet_ce_vit_all6',
            'retfound': '20260930_GDRNet_ce_retfound_all6', 'seed43': '20261013_GDRNet_ce_resnet50_all6',
            'seed44': '20261013_GDRNet_ce_resnet50_all6'}
SIM_SITES = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR', 'DDR', 'NMC images', 'NMC patient clusters']
SIM_COND = [(1.0, 0.80), (1.0, 0.825), (1.0, 0.85), (1.5, 0.80), (1.5, 0.825), (1.5, 0.85)]
AVG = 'mean of 6'
MANUSCRIPT_C4 = {'k5-k50': '0.57–0.62', 'k100': '0.742', 'half': '0.895 [0.864, 0.919]'}
MANUSCRIPT_C5 = dict(sens_ma='0.856 [0.805, 0.901]', sens_noma='about 0.26', missed_noma_share='about 0.72')


# ------------------------------------------------------------------ score access
def fake(y, key, order=True):
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    e = np.clip(y + rng.normal(0, 1.0 + 0.6 * order, len(y)), 0, 4)
    g = np.clip(np.rint(e + rng.normal(0, 0.4, len(y))), 0, 4)
    return dict(E=e, P2=1 / (1 + np.exp(-(e - 1.6) * 2)), refer0=g >= 2)


def public_file(cell, site, model):
    c = R.CELLS[cell]
    if model == 'all6':
        return os.path.join(c['pi'], f"S3__{c['bb']}__ce__all6__{site}.npz")
    return os.path.join(c['pi'], f"S2__{c['bb']}__ce__{model}__{site}.npz")


def get_public(path):
    d = R.load_public(path)
    if G['synthetic']:
        d.update(fake(d['y'], path, d['meta']['job'][4] in R.ORDER_SITES))
    return d


def nmc_models(cell):
    return R.nmc_runs(cell) + [('all6', ALL6_RUN[cell])]


def get_nmc(cell, run):
    data, sd = R.nmc_set(G['B'])
    if G['synthetic']:
        return dict(fake(sd['y'], run), y=sd['y'], pos=sd['y'] >= 2)
    return R.load_nmc(cell, run)


def stat(rec, name, arr):
    arr = np.asarray(arr, float)
    rec[name] = float(arr[0])
    rec[f'{name}_lo'], rec[f'{name}_hi'] = R.ci(arr[1:])


# ------------------------------------------------------------------ C1 and C5 (NMC jobs)
def step1_arrays(pos, scores, refer, W):
    s_, p_ = R.DIAG.wsensspec(refer[None, :], pos, W)
    out = dict(locked_sens=s_[:, 0].astype(float), locked_spec=p_[:, 0].astype(float))
    for sc in SCORES:
        out[f'spec85_{sc}'] = R.DIAG.spec85(scores[sc], pos, W)
    return out


def noma_mask():
    data, sd = R.nmc_set(G['B'])
    rows = sorted(csv.DictReader(open(os.path.join(R.NMC.OUT, 'stage2', 'task0', 'images_final.csv'))),
                  key=lambda r: r['image_id'])
    assert [r['image_id'] for r in rows] == list(data['image_id'])
    return np.array([r['no_ma_stage2'] == 'True' for r in rows])[sd['idx']]


def nmc_job(args):
    cell, model, run = args
    data, sd = R.nmc_set(G['B'])
    d = get_nmc(cell, run)
    y, pc, npat, W1 = sd['y'], sd['pc'], sd['n_pat'], sd['W1']
    pos = y >= 2
    sc = {'E': d['E'], 'P2': d['P2']}
    out = dict(cell=cell, model=model, image=step1_arrays(pos, sc, d['refer0'], W1),
               n_img=(int(pos.sum()), int((~pos).sum())))
    first = np.array([np.nonzero(pc == p)[0][0] for p in range(npat)])
    Wp = W1[:, first]
    assert np.array_equal(Wp[:, pc], W1)
    pp = np.zeros(npat, bool)
    np.logical_or.at(pp, pc, pos)
    rp = np.zeros(npat, bool)
    np.logical_or.at(rp, pc, d['refer0'])
    mx = {}
    for k, v in sc.items():
        m = np.full(npat, -np.inf)
        np.maximum.at(m, pc, v)
        mx[k] = m
    out['patient'] = step1_arrays(pp, mx, rp, Wp)
    out['n_pat'] = (int(pp.sum()), int((~pp).sum()))
    # step1_diagnosis-style per-image jackknife for C3b: leave one patient out
    jack = {}
    for k, v in sc.items():
        jack[k] = np.array([R.DIAG.spec85(v[pc != p], pos[pc != p], np.ones((1, int((pc != p).sum())), int))[0]
                            for p in range(npat)])
    out['jack'] = jack
    if cell == 'main':
        nm = noma_mask()
        W = np.asarray(W1, np.float64)
        ref = d['refer0']
        miss = pos & ~ref
        with np.errstate(invalid='ignore', divide='ignore'):
            out['c5'] = dict(sens_ma=(W @ (ref & pos & ~nm)) / (W @ (pos & ~nm)),
                             sens_noma=(W @ (ref & pos & nm)) / (W @ (pos & nm)),
                             missed_noma_share=(W @ (miss & nm)) / (W @ miss),
                             n_missed=int(miss.sum()), n_missed_noma=int((miss & nm).sum()),
                             n_ma=int((pos & ~nm).sum()), n_noma=int((pos & nm).sum()))
    return out


# ------------------------------------------------------------------ C3b public jobs
def jack_spec85(score, pos):
    """Leave-one-image-out spec85 (unit weights), analytic; same threshold rule as D22.spec85."""
    ps, ns = score[pos], score[~pos]
    P, N = len(ps), len(ns)
    o = np.argsort(-ps, kind='mergesort')
    psd = ps[o]
    nb = np.sort(ns)
    k = int(np.argmax(np.arange(1, P + 1) * 100 >= 85 * P))
    t = psd[k]
    below = np.searchsorted(nb, t, side='left')
    out = np.empty(len(score))
    out[np.nonzero(~pos)[0]] = (below - (ns < t)) / (N - 1)
    k2 = int(np.argmax(np.arange(1, P) * 100 >= 85 * (P - 1)))
    rank = np.empty(P, int)
    rank[o] = np.arange(P)
    t2 = np.where(rank > k2, psd[k2], psd[min(k2 + 1, P - 1)])
    out[np.nonzero(pos)[0]] = np.searchsorted(nb, t2, side='left') / N
    return out


def public_bca_job(args):
    cell, site, model = args
    path = public_file(cell, site, model)
    d = get_public(path)
    W = R.PUB.img_weights(d['meta'])[:G['B'] + 1]
    sc = {'E': d['E'], 'P2': d['P2']}
    names = np.array([os.path.basename(str(p)) for p in d['z']['images']])
    return dict(cell=cell, site=site, model=model, step1=step1_arrays(d['pos'], sc, d['refer0'], W),
                jack={k: jack_spec85(v, d['pos']) for k, v in sc.items()},
                sig=zlib.crc32(names.tobytes()) ^ zlib.crc32(d['y'].tobytes()), n=(int(d['pos'].sum()), int((~d['pos']).sum())))


def bca(reps, jack, z=1.959963984540054):
    th, r = float(reps[0]), np.asarray(reps[1:], float)
    r = r[np.isfinite(r)]
    jack = np.asarray(jack, float)
    if not len(r) or not np.isfinite(th) or not np.isfinite(jack).all():
        return np.nan, np.nan, np.nan, np.nan, 'not estimable'
    p = ((r < th).sum() + 0.5 * (r == th).sum()) / len(r)
    if p <= 0 or p >= 1:
        return np.nan, np.nan, np.nan, np.nan, 'not estimable (z0)'
    z0 = norm.ppf(p)
    dd = jack.mean() - jack
    den = 6 * (dd ** 2).sum() ** 1.5
    if den == 0:
        return np.nan, np.nan, z0, np.nan, 'not estimable (a)'
    a = (dd ** 3).sum() / den
    lohi = []
    for zz in (-z, z):
        al = norm.cdf(z0 + (z0 + zz) / (1 - a * (z0 + zz)))
        lohi.append(float(np.percentile(r, 100 * al)))
    return lohi[0], lohi[1], float(z0), float(a), ''


# ------------------------------------------------------------------ C3a simulation
def sim_job(args):
    site_no, cond_no, npos, nneg, clus = args
    sig, target = SIM_COND[cond_no]
    mu = norm.ppf(target) - sig * norm.ppf(0.15)
    rng = np.random.default_rng([SEED, 1, site_no, cond_no])
    B = G['B']
    pts, los, his = [], [], []
    if clus is None:
        pos = np.r_[np.ones(npos, bool), np.zeros(nneg, bool)]
    else:
        pc, pos = clus
        npat = int(pc.max()) + 1
    n = len(pos)
    for _ in range(G['sim_reps']):
        if clus is None:
            s = np.where(pos, rng.normal(mu, sig, n), rng.normal(0, 1, n))
        else:
            u = rng.normal(0, 0.5, npat)[pc]
            e = rng.normal(0, 1, n) * np.where(pos, np.sqrt(sig ** 2 - 0.25), np.sqrt(0.75))
            s = np.where(pos, mu, 0.0) + u + e
        pt = R.DIAG.spec85(s, pos, np.ones((1, n), int))[0]
        reps = []
        for blk in range(0, B, 500):
            m = min(500, B - blk)
            if clus is None:
                W = rng.multinomial(n, np.full(n, 1.0 / n), size=m)
            else:
                W = rng.multinomial(npat, np.full(npat, 1.0 / npat), size=m)[:, pc]
            reps.append(R.DIAG.spec85(s, pos, W))
        lo, hi = R.ci(np.concatenate(reps))
        pts.append(pt)
        los.append(lo)
        his.append(hi)
    pts, los, his = map(np.array, (pts, los, his))
    cov = float(np.mean((los <= target) & (target <= his)))
    return dict(site=SIM_SITES[site_no], site_no=site_no, cond_no=cond_no, sigma_pos=sig, true_spec85=target,
                mu=round(float(mu), 6), n_pos=int(pos.sum()), n_neg=int((~pos).sum()),
                n_patients=int(clus[0].max()) + 1 if clus is not None else '', n_datasets=len(pts),
                coverage=cov, coverage_mcse=float(np.sqrt(cov * (1 - cov) / len(pts))),
                median_width=float(np.median(his - los)), boundary_rate=float(np.mean((los <= 0.825) & (0.825 <= his))),
                mean_estimate_minus_true=float(np.mean(pts) - target))


# ------------------------------------------------------------------ C4 (label_amount task-1 units)
def c4_public_job(args):
    cell, site, src, path = args
    d = get_public(path)
    z, meta, y, pos = d['z'], d['meta'], d['y'], d['pos']
    scores = {'E': d['E'], 'P2': d['P2']}
    res, sizes = {}, []
    for lab in T29.SIZES:
        units, counts = T29.public_units(z, meta, y, lab)
        if site != 'FGADR':
            res[lab] = (T29.run_units(units, scores, pos), counts)
        if cell == 'main':
            np_ = np.array([int(pos[idx].sum()) for idx, _, _ in units])
            nn_ = np.array([int((~pos[idx]).sum()) for idx, _, _ in units])
            sizes.append(dict(site=site, model=src, size=lab, unit='images', n_units=len(units),
                              ref_mean=float(np_.mean()), ref_min=int(np_.min()), ref_max=int(np_.max()),
                              nonref_mean=float(nn_.mean()), nonref_min=int(nn_.min()), nonref_max=int(nn_.max())))
    return cell, site, src, res, sizes


def c4_nmc_sizes():
    data, sd = R.nmc_set(G['B'])
    y, pats = sd['y'], sd['pats']
    rows = []
    for lab in T29.SIZES:
        units, _ = T29.nmc_units(lab)
        rp, nr = [], []
        for idx, _, _ in units:
            ref = {}
            for p, s in zip(pats[idx], y[idx]):
                ref[p] = ref.get(p, False) or s >= 2
            rp.append(sum(ref.values()))
            nr.append(len(ref) - sum(ref.values()))
        rp, nr = np.array(rp), np.array(nr)
        rows.append(dict(site='NMC', model='-', size=lab, unit='patients', n_units=len(units),
                         ref_mean=float(rp.mean()), ref_min=int(rp.min()), ref_max=int(rp.max()),
                         nonref_mean=float(nr.mean()), nonref_min=int(nr.min()), nonref_max=int(nr.max())))
    return rows


def run_any(job):
    kind, a = job
    if kind == 'nmc':
        return nmc_job(a)
    if kind == 'pub':
        return public_bca_job(a)
    if kind == 'sim':
        return sim_job(a)
    if kind == 'c4':
        return c4_public_job(a)
    if kind == 'c4n':
        return c4_nmc_sizes()


# ------------------------------------------------------------------ previous values for reproduction checks
def prev_values():
    """-> {(cell, model_type, source, target, score, metric): (estimate, lo, hi)} from step1_diagnosis (corrected / original) and seeds."""
    out = {}

    def take(path, cell, bb, ok):
        for r in csv.DictReader(open(path)):
            if r['backbone'] == bb and r['head'] == 'ce' and r['model_type'] in ('S2', 'S3') and ok(r):
                key = (cell, r['model_type'], r['train_site_or_heldout'], r['target'], r['score'], r['metric'])
                out[key] = (float(r['estimate']), float(r['lo']), float(r['hi']))
    for cell in ('main', 'vit', 'retfound'):
        bb = R.CELLS[cell]['bb']
        take(T29.DIAG_CORR, cell, bb, lambda r: r['target'] != 'NMC' and r['set'] == '-')
        take(T29.DIAG_ORIG, cell, bb, lambda r: r['target'] == 'NMC' and r['set'] == 'main')
    for cell, p in T29.SEEDS_DIAG.items():
        take(p, cell, 'resnet50', lambda r: (r['target'] != 'NMC' and r['set'] == '-') or
             (r['target'] == 'NMC' and r['set'] == 'main'))
    return out


def prev_key(cell, model, site, sc, metric):
    if model == 'all6':
        return (cell, 'S3', 'all6', site, sc, metric)
    if model == AVG:
        return (cell, 'S2', 'lodo mean', site, sc, metric)
    return (cell, 'S2', model, site, sc, metric)


# ------------------------------------------------------------------ aggregation
def diag_rec(rec, a, models=None):
    """a: dict of (B+1,) arrays (locked_sens, locked_spec, spec85_E, spec85_P2)."""
    stat(rec, 'locked_sens', a['locked_sens'])
    stat(rec, 'locked_spec', a['locked_spec'])
    for sc in SCORES:
        stat(rec, f'spec85_{sc}', a[f'spec85_{sc}'])
        rec[f'diagnosis_{sc}'] = R.DIAG.category(rec['locked_sens'], rec['locked_spec'], rec[f'spec85_{sc}'])
        rec[f'boundary_{sc}'] = bool(rec[f'spec85_{sc}_lo'] <= 0.825 <= rec[f'spec85_{sc}_hi'])
        if models:
            rec[f'n_models_same_{sc}'] = sum(R.DIAG.category(float(m['locked_sens'][0]), float(m['locked_spec'][0]),
                                                            float(m[f'spec85_{sc}'][0])) == rec[f'diagnosis_{sc}']
                                             for m in models)
    rec['score_disagreement'] = rec['diagnosis_E'] != rec['diagnosis_P2']
    rec['target_boundary'] = bool(rec['locked_sens_lo'] <= 0.85 <= rec['locked_sens_hi'] or
                                  rec['locked_spec_lo'] <= 0.825 <= rec['locked_spec_hi'])
    return rec


def mean_arrays(lst):
    return {k: np.nanmean(np.stack([x[k] for x in lst]), 0) for k in lst[0]}


def c1_rows(nmc, prev, repro):
    rows = []
    for cell in R.CELLS:
        mine = [r for r in nmc if r['cell'] == cell]
        lodo = [r for r in mine if r['model'] != 'all6']
        groups = [(r['model'], [r]) for r in lodo] + [(AVG, lodo)] + [('all6', [r for r in mine if r['model'] == 'all6'])]
        for model, rr in groups:
            for unit in ('patient', 'image'):
                a = mean_arrays([r[unit] for r in rr])
                npn = rr[0]['n_pat'] if unit == 'patient' else rr[0]['n_img']
                rec = dict(cell=cell, model=model, unit=unit, n_models=len(rr), n_ref=npn[0], n_nonref=npn[1])
                diag_rec(rec, a, [r[unit] for r in rr] if model == AVG else None)
                if unit == 'image':
                    for metric, col in (('locked_sens', 'locked_sens'), ('locked_spec', 'locked_spec'),
                                        ('spec_at_sens85', 'spec85_E'), ('spec_at_sens85', 'spec85_P2')):
                        sc = 'P2' if col.endswith('P2') else 'E'
                        ref = prev.get(prev_key(cell, model, 'NMC', sc, metric))
                        if ref is None:
                            repro.append(f'C1 no reference: {cell} {model} NMC {col}')
                        elif not G['synthetic'] and abs(ref[0] - rec[col]) > 1e-6:
                            repro.append(f'C1 differs: {cell} {model} NMC {col} now {rec[col]:.6f} vs earlier {ref[0]:.6f}')
                rows.append(rec)
    return rows


def c3b_rows(pub, nmc, prev, repro):
    rows = []
    items = [dict(cell=r['cell'], site=r['site'], model=r['model'], a=r['step1'], jack=r['jack'], sig=r.get('sig'))
             for r in pub]
    items += [dict(cell=r['cell'], site='NMC', model=r['model'], a=r['image'], jack=r['jack'], sig=0) for r in nmc]
    for cell in R.CELLS:
        for site in R.SIX + ['DDR', 'NMC']:
            mine = [x for x in items if x['cell'] == cell and x['site'] == site]
            if not mine:
                continue
            lodo = [x for x in mine if x['model'] != 'all6']
            groups = [(x['model'], [x]) for x in lodo]
            if site in ('DDR', 'NMC'):
                assert len({x['sig'] for x in lodo}) == 1, f'{cell} {site}: image order differs across models'
                groups += [(AVG, lodo), ('all6', [x for x in mine if x['model'] == 'all6'])]
            for model, xx in groups:
                a = mean_arrays([x['a'] for x in xx])
                in_table = site in R.SIX or model in (AVG, 'all6')
                for sc in SCORES:
                    reps = a[f'spec85_{sc}']
                    jack = np.mean(np.stack([x['jack'][sc] for x in xx]), 0)
                    rec = dict(cell=cell, site=site, model=model, score=sc, in_table=in_table, n_models=len(xx))
                    stat(rec, 'spec85', reps)
                    lo, hi, z0, acc, note = bca(reps, jack)
                    rec.update(bca_lo=lo, bca_hi=hi, z0=z0, accel=acc, bca_note=note,
                               jackknife_unit='patients' if site == 'NMC' else 'images')
                    rec['boundary_pct'] = bool(rec['spec85_lo'] <= 0.825 <= rec['spec85_hi'])
                    rec['boundary_bca'] = bool(np.isfinite(lo) and lo <= 0.825 <= hi) if np.isfinite(lo) else ''
                    rec['boundary_changed'] = (rec['boundary_bca'] != '' and rec['boundary_bca'] != rec['boundary_pct'])
                    ref = prev.get(prev_key(cell, model, site, sc, 'spec_at_sens85'))
                    if ref is None:
                        repro.append(f'C3b no reference: {cell} {model} {site} {sc}')
                    elif not G['synthetic'] and max(abs(ref[0] - rec['spec85']), abs(ref[1] - rec['spec85_lo']),
                                                    abs(ref[2] - rec['spec85_hi'])) > 1e-6:
                        repro.append(f"C3b differs: {cell} {model} {site} {sc} now {rec['spec85']:.6f} "
                                     f"[{rec['spec85_lo']:.6f}, {rec['spec85_hi']:.6f}] vs earlier {ref[0]:.6f} [{ref[1]:.6f}, {ref[2]:.6f}]")
                    rows.append(rec)
    return rows


def c5_rows(nmc):
    mine = [r for r in nmc if r['cell'] == 'main']
    lodo = [r for r in mine if r['model'] != 'all6']
    rows = []
    for model, rr in [(r['model'], [r]) for r in lodo] + [(AVG, lodo), ('all6', [r for r in mine if r['model'] == 'all6'])]:
        rec = dict(cell='main', model=model, n_models=len(rr), n_ref_ma=rr[0]['c5']['n_ma'], n_ref_noma=rr[0]['c5']['n_noma'])
        for k in ('sens_ma', 'sens_noma', 'missed_noma_share'):
            stat(rec, k, np.nanmean(np.stack([r['c5'][k] for r in rr]), 0))
        rec['n_missed'] = float(np.mean([r['c5']['n_missed'] for r in rr]))
        rec['n_missed_noma'] = float(np.mean([r['c5']['n_missed_noma'] for r in rr]))
        rec.update({f'manuscript_{k}': v for k, v in MANUSCRIPT_C5.items()})
        rows.append(rec)
    return rows


def e29_values():
    out = {}
    for r in csv.DictReader(open(os.path.join(R.A, 'label_amount', 'task1_curve.csv'))):
        out[(r['cell'], r['group'], r['score'], r['size'])] = tuple(float(r[k]) for k in
                                                                    ('agree_bacc', 'agree_bacc_lo', 'agree_bacc_hi'))
    return out


C4_GROUPS = [('public sites pooled (GDRBench without FGADR + DDR)', R.GDR5 + ['DDR']), ('GDRBench (without FGADR)', R.GDR5),
             ('site: DDR', ['DDR'])]


def c4_rows(c4, repro):
    e29 = e29_values()
    rows = []
    B = G['B']
    for si, lab in enumerate(T29.SIZES):
        for gi, (gname, sites) in enumerate(C4_GROUPS):
            pairs = sorted({(s, src) for cell, s, src, res, _ in c4 if s in sites and res})
            site_cl = sorted({s for s, _ in pairs})
            modes = [('unit_resample(label_amount)', None)]
            if gname.startswith('public'):
                modes += [('cluster_site', [site_cl.index(s) for s, _ in pairs]), ('cluster_pair', list(range(len(pairs))))]
            elif gname.startswith('GDRBench'):
                modes += [('cluster_site(=pair)', list(range(len(pairs))))]
            else:
                modes += [('cluster_pair', list(range(len(pairs))))]
            for mi, (mname, cl_of) in enumerate(modes):
                if cl_of is not None:
                    K = max(cl_of) + 1
                    rng = np.random.default_rng([SEED, 4, gi * 10 + mi, si])
                    mult = np.vstack([np.ones((1, K)), rng.multinomial(K, np.full(K, 1.0 / K), size=B)])
                for cell in R.CELLS:
                    for sc in SCORES:
                        items = []
                        for (s, src) in pairs:
                            r = [x for x in c4 if x[0] == cell and x[1] == s and x[2] == src][0]
                            A, counts = r[3][lab][0][sc], r[3][lab][1]
                            tr = T29.truth_table_cache[(cell, src, s, sc)]
                            if cl_of is not None:
                                counts = np.repeat(mult[:, cl_of[pairs.index((s, src))]][:, None], A.shape[0], 1)
                            items.append((A, tr, counts))
                        reps, ext = T29.agree(items)
                        b = reps['agree_bacc']
                        rec = dict(cell=cell, group=gname, score=sc, size=lab, method=mname, n_pairs=len(pairs),
                                   n_clusters=(max(cl_of) + 1) if cl_of is not None else '', n_units=ext['n_units'],
                                   n_undefined_reps=int((~np.isfinite(b[1:])).sum()))
                        stat(rec, 'agree_bacc', b)
                        stat(rec, 'agree_sens', reps['agree_sens'])
                        stat(rec, 'agree_spec', reps['agree_spec'])
                        if cl_of is None:
                            ref = e29.get((cell, gname, sc, lab))
                            if ref is None:
                                repro.append(f'C4 no reference: {cell} {gname} {sc} {lab}')
                            else:
                                rec['e29_agree_bacc'], rec['e29_lo'], rec['e29_hi'] = ref
                                if not G['synthetic'] and max(abs(ref[0] - rec['agree_bacc']), abs(ref[1] - rec['agree_bacc_lo']),
                                                              abs(ref[2] - rec['agree_bacc_hi'])) > 1e-9:
                                    repro.append(f"C4 differs: {cell} {gname} {sc} {lab} now {rec['agree_bacc']:.6f} vs label_amount {ref[0]:.6f}")
                        rows.append(rec)
    return rows


# ------------------------------------------------------------------ main
def jacktest():
    rng = np.random.default_rng(1)
    for trial in range(200):
        n = int(rng.integers(8, 60))
        pos = rng.random(n) < rng.uniform(0.2, 0.8)
        if pos.sum() < 2 or (~pos).sum() < 2:
            continue
        s = np.round(rng.normal(pos * 1.0, 1, n), int(rng.integers(0, 3)))     # ties included
        a = jack_spec85(s, pos)
        b = np.array([R.DIAG.spec85(s[np.arange(n) != i], pos[np.arange(n) != i], np.ones((1, n - 1), int))[0]
                      for i in range(n)])
        assert np.allclose(a, b), (trial, a, b)
    print('jacktest ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic', 'jacktest'])
    ap.add_argument('--procs', type=int, default=40)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--nboot', type=int, default=2000)
    ap.add_argument('--sim_reps', type=int, default=500)
    a = ap.parse_args()
    if a.stage == 'jacktest':
        jacktest()
        return
    R.check_env()
    R.prereg_ok(OUT, PREREG_SHA)
    if a.stage == 'synthetic':
        assert not a.out.startswith(R.A)
        G.update(synthetic=True, B=a.nboot, sim_reps=a.sim_reps)
        T29.G.update(B=a.nboot)
    else:
        assert a.out == OUT and a.nboot == 2000 and a.sim_reps == 500
        lock = os.path.join(OUT, 'ran.json')
        assert not os.path.exists(lock)
        json.dump(dict(start=R.NMC.now(), prereg_sha256=PREREG_SHA), open(lock, 'w'))
    os.makedirs(a.out, exist_ok=True)
    t0 = R.NMC.now()
    T29.truth_table_cache = T29.truth_table()
    data, sd = R.nmc_set(G['B'])
    # simulation sizes (main-cell per_image y; NMC main set)
    sim = []
    for i, t in enumerate(R.SIX + ['DDR']):
        src = f'lodo-{t}' if t != 'DDR' else 'lodo-APTOS'
        y = np.load(public_file('main', t, src))['y'].astype(int)
        sim.append(('sim', (i, None, int((y >= 2).sum()), int((y < 2).sum()), None)))
    posn = sd['y'] >= 2
    sim.append(('sim', (7, None, int(posn.sum()), int((~posn).sum()), None)))
    sim.append(('sim', (8, None, 0, 0, (sd['pc'], posn))))
    sim = [(k, (s, c, npos, nneg, cl)) for k, (s, _, npos, nneg, cl) in sim for c in range(len(SIM_COND))]
    jobs = sim
    jobs += [('nmc', (c, m, run)) for c in R.CELLS for m, run in nmc_models(c)]
    jobs += [('pub', (c, t, f'lodo-{t}')) for c in R.CELLS for t in R.SIX]
    jobs += [('pub', (c, 'DDR', f'lodo-{t}')) for c in R.CELLS for t in R.SIX]
    jobs += [('pub', (c, 'DDR', 'all6')) for c in R.CELLS]
    jobs += [('c4', (c, s, src, p)) for c in R.CELLS for s, src, p in R.public_jobs(c)
             if (s in R.GDR5 and src == f'lodo-{s}') or s == 'DDR' or (c == 'main' and s == 'FGADR' and src == 'lodo-FGADR')]
    jobs += [('c4n', None)]
    jobs.sort(key=lambda j: 0 if j[0] == 'sim' and j[1][0] in (6,) else 1)       # longest first
    with Pool(a.procs) as pool:
        out = pool.map(run_any, jobs, chunksize=1)
    res = {k: [o for (kk, _), o in zip(jobs, out) if kk == k] for k in ('sim', 'nmc', 'pub', 'c4', 'c4n')}
    prev = prev_values()
    repro = []
    c1 = c1_rows(res['nmc'], prev, repro)
    c3b = c3b_rows(res['pub'], res['nmc'], prev, repro)
    c4 = c4_rows(res['c4'], repro)
    sizes = [s for r in res['c4'] for s in r[4]] + res['c4n'][0]
    c5 = c5_rows(res['nmc'])
    W = R.NMC.write_csv
    W(os.path.join(a.out, 'c1_patient.csv'), c1)
    W(os.path.join(a.out, 'c3_sim.csv'), sorted(res['sim'], key=lambda r: (r['site_no'], r['cond_no'])))
    W(os.path.join(a.out, 'c3_bca.csv'), c3b)
    W(os.path.join(a.out, 'c4_cluster.csv'), c4)
    W(os.path.join(a.out, 'c4_sizes.csv'), sizes)
    W(os.path.join(a.out, 'c5_noMA.csv'), c5)
    json.dump(dict(start=t0, end=R.NMC.now(), prereg_sha256=PREREG_SHA, B=G['B'], sim_reps=G['sim_reps'],
                   synthetic=G['synthetic'], script_sha256=R.NMC.sha(os.path.abspath(__file__)), n_jobs=len(jobs),
                   repro_messages=repro), open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print('done', len(c1), len(c3b), len(c4), len(sizes), len(c5), 'repro messages', len(repro))
    for m in repro[:40]:
        print(m)


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        main()
