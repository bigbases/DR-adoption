"""additional_checks: further checks. Plan: sha256 in preregistration/additional_checks/prereg_record.json (plan not distributed). CPU only, saved scores only.
  task 1 (R5)  out-of-sample check of spec@sens85: threshold fitted on the whole calibration side, applied to eval side
  task 2 (R6)  agreement between diagnoses on the two disjoint halves (+ label_amount 'half' bAcc recomputed)
  task 3 (S17) Retinal-Lesions Step 1 with consensus vs EyePACS grades as reference

  $E python analysis/additional_checks.py run [--procs 40]
  $E python analysis/additional_checks.py synthetic --out <scratch> [--nboot 200]   (random scores)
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

HERE = os.path.dirname(os.path.abspath(__file__))
import lib_review as R  # noqa: E402
import rq2_label_budget as LB  # noqa: E402
import lib_refstd as REF  # noqa: E402

OUT = f'{R.A}/additional_checks'
PREREG_SHA = '9a8a835868b6308c8c5b0060b85e7177277fcb35bb61020d7f8d8b929c6b5d0f'
SCORES = ['E', 'P2']
G = dict(B=2000, synthetic=False)


def fake_scores(y, key, noisy):
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    e = np.clip(y + rng.normal(0, 1.0 + 0.6 * noisy, len(y)), 0, 4)
    return {'E': e, 'P2': 1 / (1 + np.exp(-(e - 1.6) * 2))}


# ------------------------------------------------------------------ shared per-unit pieces
def cal_threshold(score, pos):
    """step1_diagnosis spec85 threshold with unit weights: highest t with share of positives scoring >= t at least 0.85."""
    ps = np.sort(score[pos])[::-1]
    if len(ps) == 0:
        return np.nan
    k = int(np.argmax(np.arange(1, len(ps) + 1) * 100 >= 85 * len(ps)))
    return ps[k]


def judge_pt(score, pos):
    """1 order problem / 0 reachable / nan (point, unit weights)."""
    if not (pos.any() and (~pos).any()):
        return np.nan
    return float(R.DIAG.spec85(score, pos, np.ones((1, len(score)), int))[0] < 0.825)


def unit_block(scores, pos, Wfull, Weval, units):
    """units: list of (cal idx, eval bool mask). -> per score: R5 arrays and R6 judgements."""
    out = {}
    U = len(units)
    for sc, v in scores.items():
        B1 = Weval.shape[0]
        sens = np.full((B1, U), np.nan)
        spec = np.full((B1, U), np.nan)
        s85e = np.full((B1, U), np.nan)
        jc = np.full(U, np.nan)
        je = np.full(U, np.nan)
        for ui, (cal, ev) in enumerate(units):
            calm = np.zeros(len(v), bool)
            calm[cal] = True
            jc[ui] = judge_pt(v[calm], pos[calm])
            je[ui] = judge_pt(v[ev], pos[ev])
            t = cal_threshold(v[calm], pos[calm])
            if not np.isfinite(t):
                continue
            refer = v >= t
            Wf = (Weval * ev[None, :]).astype(np.float64)             # eval side only
            tp = Wf @ (refer & pos).astype(float)
            P = Wf @ pos.astype(float)
            tn = Wf @ (~refer & ~pos).astype(float)
            N = Wf @ (~pos).astype(float)
            with np.errstate(invalid='ignore', divide='ignore'):
                sens[:, ui] = tp / P
                spec[:, ui] = tn / N
            s85e[:, ui] = R.DIAG.spec85(v[ev], pos[ev], Weval[:, ev])
        with np.errstate(invalid='ignore'):
            met = ((sens > 0.85) & (spec > 0.825)).astype(float)
        met[~np.isfinite(sens)] = np.nan
        out[sc] = dict(full=R.DIAG.spec85(v, pos, Wfull), sens=np.nanmean(sens, 1), spec=np.nanmean(spec, 1),
                       s85e=np.nanmean(s85e, 1), met=np.nanmean(met, 1), jc=jc, je=je)
    return out


# ------------------------------------------------------------------ jobs
def public_job(args):
    cell, site, src, path = args
    d = R.load_public(path)
    z, meta, y, pos = d['z'], d['meta'], d['y'], d['pos']
    scores = {'E': d['E'], 'P2': d['P2']}
    if G['synthetic']:
        scores = fake_scores(y, path, site in R.ORDER_SITES)
    W = R.PUB.img_weights(meta)[:G['B'] + 1]
    ul = R.PUB.units(meta, 'half')
    units = [(R.PUB.labelled_items(z, meta, rep, li), z['eval_mask'][rep].astype(bool)) for rep, li in ul]
    counts = R.PUB.unit_counts(len(ul), meta['set_code'], meta['dom_idx'], 'half')[:G['B'] + 1]
    return dict(cell=cell, site=site, src=src, res=unit_block(scores, pos, W, W, units), counts=counts)


def nmc_job(args):
    cell, src, run = args
    data, sd = R.nmc_set(G['B'])
    y = sd['y']
    pos = y >= 2
    if G['synthetic']:
        scores = fake_scores(y, run, True)
    else:
        d = R.load_nmc(cell, run)
        scores = {'E': d['E'], 'P2': d['P2']}
    U = sd['units']['half']
    units = [(u['cal'], np.asarray(u['ev'], bool)) for u in U]
    counts = R.counts_from_index(sd['R']['half'], len(U))
    return dict(cell=cell, site='NMC', src=src, res=unit_block(scores, pos, sd['W1'], sd['W2'], units),
                counts=counts)


def s17_job(args):
    cell, path = args
    d = R.load_public(path)
    meta = d['meta']
    names = [os.path.splitext(os.path.basename(str(p)))[0] for p in d['z']['images']]
    paths, Cg, Eg = REF.rldr_grades()
    gmap = {os.path.splitext(os.path.basename(str(p)))[0]: (c, e) for p, c, e in zip(paths, Cg, Eg)}
    C = np.array([gmap[n][0] for n in names])
    E = np.array([gmap[n][1] for n in names])
    assert np.array_equal(C, d['y']), 'consensus != per_image y'
    scores = {'E': d['E'], 'P2': d['P2']}
    if G['synthetic']:
        scores = fake_scores(d['y'], path, True)
    W = R.PUB.img_weights(meta)[:G['B'] + 1]
    rows = []
    for ref, g in (('consensus', C), ('eyepacs', E)):
        pos = g >= 2
        s_, p_ = R.DIAG.wsensspec(d['refer0'][None, :], pos, W)
        rec = dict(cell=cell, reference=ref, n_pos=int(pos.sum()), n_neg=int((~pos).sum()))
        for nm, arr in (('locked_sens', s_[:, 0]), ('locked_spec', p_[:, 0])):
            rec[nm] = float(arr[0])
            rec[f'{nm}_lo'], rec[f'{nm}_hi'] = R.ci(arr[1:])
        for sc, v in scores.items():
            a = R.DIAG.spec85(v, pos, W)
            rec[f'spec85_{sc}'] = float(a[0])
            rec[f'spec85_{sc}_lo'], rec[f'spec85_{sc}_hi'] = R.ci(a[1:])
            rec[f'diagnosis_{sc}'] = R.DIAG.category(rec['locked_sens'], rec['locked_spec'], rec[f'spec85_{sc}'])
            rec[f'boundary_{sc}'] = bool(rec[f'spec85_{sc}_lo'] <= 0.825 <= rec[f'spec85_{sc}_hi'])
        rec['score_disagreement'] = rec['diagnosis_E'] != rec['diagnosis_P2']
        rec['target_boundary'] = bool(rec['locked_sens_lo'] <= 0.85 <= rec['locked_sens_hi'] or
                                      rec['locked_spec_lo'] <= 0.825 <= rec['locked_spec_hi'])
        rows.append(rec)
    return rows


def run_any(job):
    kind, a = job
    return public_job(a) if kind == 'pub' else nmc_job(a) if kind == 'nmc' else s17_job(a)


# ------------------------------------------------------------------ step1_diagnosis full-image spec85 (for reproduction)
def diag_full_values():
    out = {}

    def take(path, cell, bb, ok):
        for r in csv.DictReader(open(path)):
            if (r['level'] == 'model' and r['metric'] == 'spec_at_sens85' and r['model_type'] == 'S2'
                    and r['backbone'] == bb and r['head'] == 'ce' and ok(r)):
                out[(cell, r['train_site_or_heldout'], r['target'], r['score'])] = float(r['estimate'])
    for cell in ('main', 'vit', 'retfound'):
        bb = R.CELLS[cell]['bb']
        take(LB.DIAG_CORR, cell, bb, lambda r: r['target'] != 'NMC' and r['set'] == '-')
        take(LB.DIAG_ORIG, cell, bb, lambda r: r['target'] == 'NMC' and r['set'] == 'main')
    for cell, p in LB.SEEDS_DIAG.items():
        take(p, cell, 'resnet50', lambda r: (r['target'] != 'NMC' and r['set'] == '-') or
             (r['target'] == 'NMC' and r['set'] == 'main'))
    return out


def stat(rec, name, arr):
    rec[name] = float(arr[0])
    rec[f'{name}_lo'], rec[f'{name}_hi'] = R.ci(np.asarray(arr)[1:])


# ------------------------------------------------------------------ aggregation
def r5_rows(res, truth):
    rows = []
    for cell in R.CELLS:
        for site in R.SIX + ['DDR', 'NMC']:
            mine = [r for r in res if r['cell'] == cell and r['site'] == site]
            if not mine:
                continue
            for sc in SCORES:
                groups = [(r['src'], [r]) for r in mine]
                if site in ('DDR', 'NMC'):
                    groups.append(('mean of 6', mine))
                for model, rr in groups:
                    a = {k: np.mean([r['res'][sc][k] for r in rr], 0) for k in ('full', 'sens', 'spec', 's85e', 'met')}
                    tv = [truth.get((cell, r['src'], site, sc), np.nan) for r in rr]
                    rec = dict(cell=cell, site=site, model=model, score=sc, n_models=len(rr),
                               truth_order_share=float(np.nanmean(tv)))
                    stat(rec, 'spec85_full', a['full'])
                    stat(rec, 'spec85_eval', a['s85e'])
                    stat(rec, 'spec_eval_at_t', a['spec'])
                    stat(rec, 'sens_eval_at_t', a['sens'])
                    stat(rec, 'gap_full_minus_transfer', a['full'] - a['spec'])
                    stat(rec, 'target_met_rate', a['met'])
                    ts = rec['truth_order_share']
                    rec['diagnosis_full'] = 'ordering problem' if ts == 1 else 'reachable' if ts == 0 else f'mixed({ts:.2f})'
                    if rec['diagnosis_full'] == 'ordering problem':
                        rec['verdict'] = ('target specificity not met out of sample' if rec['spec_eval_at_t_hi'] < 0.825
                                          else 'out-of-sample check uncertain')
                    else:
                        rec['verdict'] = ''
                    rows.append(rec)
    return rows


def kappa_agree(items):
    n = {k: 0.0 for k in ('11', '10', '01', '00')}
    nun = 0
    for jc, je, c in items:
        ok = np.isfinite(jc) & np.isfinite(je)
        nun += int((~ok).sum())
        a, b = np.where(ok, jc, 0), np.where(ok, je, 0)
        for key, m in (('11', ok & (a == 1) & (b == 1)), ('10', ok & (a == 1) & (b == 0)),
                       ('01', ok & (a == 0) & (b == 1)), ('00', ok & (a == 0) & (b == 0))):
            n[key] = n[key] + (c * m).sum(1)
    tot = n['11'] + n['10'] + n['01'] + n['00']
    with np.errstate(invalid='ignore', divide='ignore'):
        po = (n['11'] + n['00']) / tot
        pc1, pe1 = (n['11'] + n['10']) / tot, (n['11'] + n['01']) / tot
        pe = pc1 * pe1 + (1 - pc1) * (1 - pe1)
        kap = (po - pe) / (1 - pe)
    return po, kap, nun


def r6_rows(res, truth):
    groups = {'public sites pooled (GDRBench without FGADR + DDR)': R.GDR5 + ['DDR'], 'FGADR': ['FGADR'], 'NMC': ['NMC']}
    rows = []
    for cell in R.CELLS:
        for gname, sites in groups.items():
            for sc in SCORES:
                mine = [r for r in res if r['cell'] == cell and r['site'] in sites]
                po, kap, nun = kappa_agree([(r['res'][sc]['jc'], r['res'][sc]['je'], r['counts']) for r in mine])
                items = []
                for r in mine:
                    jc = r['res'][sc]['jc']
                    A = np.column_stack([jc, np.full_like(jc, np.nan), np.full_like(jc, np.nan), np.zeros_like(jc)])
                    items.append((A, truth[(cell, r['src'], r['site'], sc)], r['counts']))
                rep, _ = LB.agree(items)
                tv = [truth[(cell, r['src'], r['site'], sc)] for r in mine]
                rec = dict(cell=cell, group=gname, score=sc, n_models_targets=len(mine),
                           n_units=int(sum(len(r['res'][sc]['jc']) for r in mine)), n_unjudgeable=nun,
                           n_truth_order=int(np.nansum(tv)), n_truth_reach=int(np.sum(np.array(tv) == 0)))
                stat(rec, 'agree_halves', po)
                stat(rec, 'kappa_halves', kap)
                stat(rec, 'bacc_half_vs_all', rep['agree_bacc'])
                rows.append(rec)
    return rows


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
        LB.G.update(B=a.nboot)
    else:
        assert a.out == OUT and a.nboot == 2000
        lock = os.path.join(OUT, 'ran.json')
        assert not os.path.exists(lock)
        json.dump(dict(start=R.NMC.now(), prereg_sha256=PREREG_SHA), open(lock, 'w'))
    os.makedirs(a.out, exist_ok=True)
    t0 = R.NMC.now()
    truth = LB.truth_table()
    R.nmc_set(G['B'])
    jobs = [('pub', (c, s, src, p)) for c in R.CELLS for s, src, p in R.public_jobs(c)] + \
           [('nmc', (c, src, run)) for c in R.CELLS for src, run in R.nmc_runs(c)] + \
           [('s17', (c, p)) for c in R.CELLS for s, src, p in R.public_jobs(c) if s == 'RLDR' and src == 'lodo-RLDR']
    with Pool(a.procs) as pool:
        out = pool.map(run_any, jobs, chunksize=1)
    res = [o for (k, _), o in zip(jobs, out) if k != 's17']
    s17 = [row for (k, _), o in zip(jobs, out) if k == 's17' for row in o]
    r5 = r5_rows(res, truth)
    r6 = r6_rows(res, truth)
    # reproduction checks
    diag = diag_full_values()
    repro = []
    for r in res:
        for sc in SCORES:
            ref = diag.get((r['cell'], r['src'], r['site'], sc))
            got = float(r['res'][sc]['full'][0])
            if ref is not None and not G['synthetic'] and abs(ref - got) > 1e-6:
                repro.append(f"spec85_full {r['cell']} {r['src']} {r['site']} {sc}: additional_checks {got:.6f} vs step1_diagnosis {ref:.6f}")
    R.NMC.write_csv(os.path.join(a.out, 'r5_oos.csv'), r5)
    R.NMC.write_csv(os.path.join(a.out, 'r6_halfagree.csv'), r6)
    R.NMC.write_csv(os.path.join(a.out, 's17_rl_refstd.csv'), s17)
    json.dump(dict(start=t0, end=R.NMC.now(), prereg_sha256=PREREG_SHA, B=G['B'], synthetic=G['synthetic'],
                   script_sha256=R.NMC.sha(os.path.abspath(__file__)), n_jobs=len(jobs), repro_mismatches=repro),
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print('done', len(r5), len(r6), len(s17), 'repro mismatches', len(repro))


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        main()
