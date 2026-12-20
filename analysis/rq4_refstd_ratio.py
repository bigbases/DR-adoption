"""reference_standard task 2: label-only boundary shift on Retinal-Lesions vs between-site boundary shift.

Score E[y] (CE softmax / CORAL probs). Boundaries M2 (grade-mean midpoints, main) and M3 (recal_benchmark grid search).
  Delta_ref,k  = tau^E_k - tau^C_k             (same 1,593 RLDR images, EyePACS vs consensus labels)
  Delta_site,k = tau^tgt_k - tau^src_k         (unseen target, own labels; RLDR with C) - source held-out
  R_k = |Delta_ref,k| / median_targets |Delta_site,k|;  R = mean of the point-estimable R_k
Bootstrap: RLDR, every target site and the source held-out set resampled separately (image level, 2,000).

Stages:
  run             models 0-31 (30 single-source, GDRNet ResNet-50 / ViT lodo-RLDR), once (lock task2/ran.json)
  run_retfound    model 32 (GDRNet RETFound lodo-RLDR, after backbones), once (lock task2/retfound/ran.json)
  synthetic       random scores / labels with the same structure, written to --out (scratch, discarded)
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import os
from multiprocessing import Pool

import numpy as np

import lib_refstd as C

K = C.K
DOMS = C.DOMS
SRCS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR']
BBS = ['resnet50', 'vit', 'retfound']
HEADS = ['ce', 'coral']
METHODS = ['M2', 'M3']
MULTISOURCE_T = os.path.join(C.SSD, 'results', 'outputs_multisource', 'ordinal_recalib', 'target_outputs')
BACKBONES_O = os.path.join(C.SSD, 'results', 'backbones', 'outputs')


def model_specs():
    specs = []
    for bb in BBS:
        for hd in HEADS:
            for src in SRCS:
                rid = f"{'20260821_ERM_coral' if hd == 'coral' else '20260911_ERM_ce'}_{bb}_single-{src}"
                specs.append(dict(setting='S1', backbone=bb, head=hd, source=src, run=rid, kind='single'))
    specs.append(dict(setting='S2', backbone='resnet50', head='ce', source='lodo-RLDR',
                      run='20260901_GDRNet_ce_resnet50_lodo-RLDR', kind='multisource'))
    for bb in ('vit', 'retfound'):
        specs.append(dict(setting='S2', backbone=bb, head='ce', source='lodo-RLDR',
                          run=f'20260930_GDRNet_ce_{bb}_lodo-RLDR', kind='backbones'))
    for i, s in enumerate(specs):
        s['idx'] = i
    return specs


# ------------------------------------------------------------------ loading
def keep_mask(paths, excl):
    rel = np.array([C.rel_path(p) for p in paths])
    return ~np.isin(rel, list(excl)), rel


def load_model(spec):
    """-> dict(src=(E, y) or None, src_info, tgt={D: (E, y)}, rldr=(E, yC, yE), notes)"""
    excl = C.exclusions()
    rp, yC, yE = C.rldr_grades()
    rldr_rel = np.array([C.rel_path(p) for p in rp])
    info, notes = [], []

    def finish(E_by_dom, y_by_dom, split_by_dom, path_by_dom, src_doms):
        tgt, srcE, srcy = {}, [], []
        for d in E_by_dom:
            keep, rel = keep_mask(path_by_dom[d], excl)
            n_ex = int((~keep).sum())
            if d == 'RLDR':
                assert np.array_equal(rel, rldr_rel), 'RLDR order mismatch'
                assert np.array_equal(y_by_dom[d], yC)
                rldr = (E_by_dom[d], yC, yE)
                continue
            if d in src_doms:
                m = keep & (split_by_dom[d] == 'crossval')
                srcE.append(E_by_dom[d][m])
                srcy.append(y_by_dom[d][m])
                info.append([spec['idx'], d, 'crossval', int(m.sum()),
                             int((~keep & (split_by_dom[d] == 'crossval')).sum())])
            else:
                tgt[d] = (E_by_dom[d][keep], y_by_dom[d][keep])
                if n_ex:
                    notes.append(f'{d}: {n_ex} excluded (target)')
        src = (np.concatenate(srcE), np.concatenate(srcy)) if srcE else None
        return dict(src=src, src_info=info, tgt=tgt, rldr=rldr, notes=notes)

    if spec['kind'] == 'single':
        f = np.load(os.path.join(C.SSD, 'runs', spec['run'], 'all_domains.npz'))
        names = [str(n) for n in f['domain_names']]
        Eall = C.expected_grade(f['logits'], spec['head'])
        Eb, yb, sb, pb = {}, {}, {}, {}
        for d in DOMS:
            m = f['domains'] == names.index(d)
            paths, ys, split = C.domain_table(d)
            assert np.array_equal(ys, f['labels'][m].astype(int)), 'split-file order != npz order'
            Eb[d], yb[d], sb[d], pb[d] = Eall[m], ys, split, paths
        return finish(Eb, yb, sb, pb, [spec['source']])
    if spec['kind'] == 'multisource':
        f = np.load(os.path.join(MULTISOURCE_T, spec['run'] + '.npz'))
        E = C.expected_grade(f['logits'], 'ce')
        notes.append('source held-out outputs not saved (multisource target_outputs = RLDR only); inference not allowed')
        d = finish({'RLDR': E}, {'RLDR': f['labels'].astype(int)}, {'RLDR': None},
                   {'RLDR': [str(p) for p in f['images']]}, [])
        d['notes'] = notes
        return d
    # backbones
    Eb, yb, sb, pb = {}, {}, {}, {}
    for d in DOMS:
        f = np.load(os.path.join(BACKBONES_O, spec['run'], f'{d}.npz'))
        assert str(f['head']) == 'ce'
        E = C.expected_grade(f['logits'], 'ce')
        if 'expected' in f.files:
            assert np.abs(E - f['expected']).max() < 1e-4, 'backbones expected mismatch'
        Eb[d], yb[d], sb[d] = E, f['labels'].astype(int), np.array([str(s) for s in f['split']])
        pb[d] = [str(p) for p in f['images']]
    return finish(Eb, yb, sb, pb, [x for x in DOMS if x != 'RLDR'])


# ------------------------------------------------------------------ boundaries
def bounds(method, E, y):
    est = C.estimable(y)
    if method == 'M2':
        t = np.array(C.FC.estimate_boundaries_midpoint(E, y), float)
    else:
        t = np.array(C.PDB.fit_c2(E, y), float)
    t[~est] = np.nan
    return t


def quantities(method, d, ix):
    """All boundaries / shifts for one (re)sample. ix: dict set -> index array (None = identity)."""
    def take(key, arrs):
        i = ix.get(key)
        return arrs if i is None else tuple(a[i] for a in arrs)
    E, yC, yE = take('RLDR', d['rldr'])
    q = dict(tauC=bounds(method, E, yC), tauE=bounds(method, E, yE))
    q['dref'] = q['tauE'] - q['tauC']
    q['tgt'] = {t: bounds(method, *take(t, d['tgt'][t])) for t in d['tgt']}
    if d['src'] is not None:
        q['src'] = bounds(method, *take('src', d['src']))
        q['dsite'] = {t: q['tgt'][t] - q['src'] for t in d['tgt']}
        q['dsite']['RLDR_C'] = q['tauC'] - q['src']
        q['dsite']['RLDR_E'] = q['tauE'] - q['src']
    return q


def ratio(q, targets):
    """R_k over the given targets (RLDR enters with C). -> (R_k[4], median|dsite|[4])"""
    if 'dsite' not in q:
        return np.full(4, np.nan), np.full(4, np.nan)
    M = np.stack([np.abs(q['dsite'][t]) for t in targets])
    with np.errstate(all='ignore'):
        med = np.array([np.nanmedian(M[:, k]) if np.isfinite(M[:, k]).any() else np.nan for k in range(4)])
        return np.abs(q['dref']) / med, med


def run_model(args):
    spec, d, n_boot, seed = args
    targets_all = [t for t in d['tgt']] + (['RLDR_C'] if d['src'] is not None else [])
    targets_nofg = [t for t in targets_all if t != 'FGADR']
    out = dict(spec=spec, notes=d['notes'], src_info=d['src_info'],
               n=dict(RLDR=len(d['rldr'][1]), src=None if d['src'] is None else len(d['src'][1]),
                      **{t: len(v[1]) for t, v in d['tgt'].items()}),
               grade_counts=dict(RLDR_C=np.bincount(d['rldr'][1], minlength=K).tolist(),
                                 RLDR_E=np.bincount(d['rldr'][2], minlength=K).tolist(),
                                 src=None if d['src'] is None else np.bincount(d['src'][1], minlength=K).tolist(),
                                 **{t: np.bincount(v[1], minlength=K).tolist() for t, v in d['tgt'].items()}))
    order = ['RLDR'] + [t for t in DOMS if t in d['tgt']] + (['src'] if d['src'] is not None else [])
    sizes = dict(RLDR=len(d['rldr'][1]), src=None if d['src'] is None else len(d['src'][1]),
                 **{t: len(v[1]) for t, v in d['tgt'].items()})

    def draws():  # same draws for every method (fresh generator from the same seed)
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            yield {k: rng.integers(0, sizes[k], sizes[k]) for k in order}
    for method in METHODS:
        pt = quantities(method, d, {})
        Rk, med = ratio(pt, targets_all)
        Rk_nf, med_nf = ratio(pt, targets_nofg)
        use, use_nf = np.isfinite(Rk), np.isfinite(Rk_nf)
        B = dict(tauC=[], tauE=[], dref=[], src=[], Rk=[], R=[], Rk_nf=[], R_nf=[], med=[],
                 **{f'tgt_{t}': [] for t in d['tgt']}, **{f'dsite_{t}': [] for t in targets_all + ['RLDR_E'] if t in
                                                         (pt.get('dsite') or {})})
        for ix in draws():
            q = quantities(method, d, ix)
            B['tauC'].append(q['tauC'])
            B['tauE'].append(q['tauE'])
            B['dref'].append(q['dref'])
            for t in d['tgt']:
                B[f'tgt_{t}'].append(q['tgt'][t])
            if 'src' in q:
                B['src'].append(q['src'])
                for t in q['dsite']:
                    B[f'dsite_{t}'].append(q['dsite'][t])
            r, m = ratio(q, targets_all)
            r2, _ = ratio(q, targets_nofg)
            B['Rk'].append(r)
            B['med'].append(m)
            B['Rk_nf'].append(r2)
            B['R'].append(np.mean(r[use]) if use.any() and np.isfinite(r[use]).all() else np.nan)
            B['R_nf'].append(np.mean(r2[use_nf]) if use_nf.any() and np.isfinite(r2[use_nf]).all() else np.nan)
        out[method] = dict(point=pt, Rk=Rk, med=med, R=np.mean(Rk[use]) if use.any() else np.nan, use=use,
                           Rk_nf=Rk_nf, R_nf=np.mean(Rk_nf[use_nf]) if use_nf.any() else np.nan, use_nf=use_nf,
                           boot={k: np.array(v, float) for k, v in B.items() if len(v)})
    return out


# ------------------------------------------------------------------ output
def ci(v):
    v = np.asarray(v, float)
    nn = int(np.isnan(v).sum()) if v.ndim == 1 else np.isnan(v).sum(0)
    with np.errstate(all='ignore'):
        if v.ndim == 1:
            if np.isfinite(v).sum() == 0:
                return np.nan, np.nan, nn
            return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5), nn
        lo = np.array([np.nanpercentile(v[:, k], 2.5) if np.isfinite(v[:, k]).any() else np.nan
                       for k in range(v.shape[1])])
        hi = np.array([np.nanpercentile(v[:, k], 97.5) if np.isfinite(v[:, k]).any() else np.nan
                       for k in range(v.shape[1])])
        return lo, hi, nn


def blank(point, lo, hi, nn):
    """No interval for a point-unestimable quantity (prereg: unestimable at the point estimate)."""
    bad = ~np.isfinite(np.asarray(point, float))
    lo, hi = np.where(bad, np.nan, lo), np.where(bad, np.nan, hi)
    return lo, hi, nn


def write(results, out, n_boot):
    meta_h = ['idx', 'setting', 'backbone', 'head', 'source', 'run', 'fgadr_source']

    def meta(s):
        return [s['idx'], s['setting'], s['backbone'], s['head'], s['source'], s['run'], s['source'] == 'FGADR']
    flag = 0.05 * n_boot
    src_rows, b_rows, ref_rows, site_rows, r_rows, note_rows = [], [], [], [], [], []
    for r in results:
        s = r['spec']
        for i in r['src_info']:
            src_rows.append(meta(s) + i[1:])
        if not r['src_info']:
            src_rows.append(meta(s) + ['-', 'none (not saved)', 0, 0])
        for nt in r['notes']:
            note_rows.append(meta(s) + [nt])
        for set_name, cnt in r['grade_counts'].items():
            note_rows.append(meta(s) + [f'grade counts {set_name}: {cnt}'])
        for method in METHODS:
            m = r[method]
            p, bt = m['point'], m['boot']
            sets = [('RLDR_C', p['tauC'], bt['tauC']), ('RLDR_E', p['tauE'], bt['tauE'])]
            sets += [(f'tgt_{t}', p['tgt'][t], bt[f'tgt_{t}']) for t in p['tgt']]
            if 'src' in p:
                sets.append(('src', p['src'], bt['src']))
            for nm, pv, bv in sets:
                lo, hi, nn = blank(pv, *ci(bv))
                for k in range(4):
                    b_rows.append(meta(s) + [method, nm, k + 1, pv[k], lo[k], hi[k], nn[k], nn[k] > flag])
            lo, hi, nn = blank(p['dref'], *ci(bt['dref']))
            for k in range(4):
                v = '' if not np.isfinite(p['dref'][k]) else ('differ' if (lo[k] > 0 or hi[k] < 0) else 'not_shown')
                ref_rows.append(meta(s) + [method, k + 1, p['dref'][k], lo[k], hi[k], nn[k], nn[k] > flag, v])
            if 'dsite' in p:
                for t, pv in p['dsite'].items():
                    lo, hi, nn = blank(pv, *ci(bt[f'dsite_{t}']))
                    for k in range(4):
                        site_rows.append(meta(s) + [method, t, k + 1, pv[k], lo[k], hi[k], nn[k], nn[k] > flag])
            for variant, Rk, R, use, bk, bR in [('main', m['Rk'], m['R'], m['use'], bt['Rk'], bt['R']),
                                                 ('no_FGADR_target', m['Rk_nf'], m['R_nf'], m['use_nf'],
                                                  bt['Rk_nf'], bt['R_nf'])]:
                if 'src' not in p:
                    r_rows.append(meta(s) + [method, variant, 'R', np.nan, np.nan, np.nan, n_boot, '', '',
                                             'not computable: no source held-out outputs'])
                    continue
                lo, hi, nn = blank(Rk, *ci(bk))
                unest = [str(k + 1) for k in range(4) if not use[k]]
                for k in range(4):
                    r_rows.append(meta(s) + [method, variant, f'R_{k + 1}', Rk[k], lo[k], hi[k], nn[k], nn[k] > flag,
                                             '', '' if use[k] else 'unestimable'])
                lo, hi, nn = ci(bR)
                if not np.isfinite(R):
                    v = 'not computable'
                elif method == 'M2' and variant == 'main':
                    v = 'same_scale' if lo >= 0.5 else 'smaller'
                else:
                    v = ('same_scale' if lo >= 0.5 else 'smaller') + ' (descriptive)'
                r_rows.append(meta(s) + [method, variant, 'R', R, lo, hi, nn, nn > flag, v,
                                         'unestimable k: ' + (','.join(unest) if unest else 'none')])
    C.write_csv(os.path.join(out, 'source_split_used.csv'), meta_h + ['domain', 'split', 'n_used', 'n_excluded'],
                src_rows)
    C.write_csv(os.path.join(out, 'boundaries.csv'),
                meta_h + ['method', 'set', 'k', 'tau', 'lo95', 'hi95', 'n_nan_boot', 'nan_over_5pct'], b_rows)
    C.write_csv(os.path.join(out, 'delta_ref.csv'),
                meta_h + ['method', 'k', 'delta_ref', 'lo95', 'hi95', 'n_nan_boot', 'nan_over_5pct', 'ci_excludes_0'],
                ref_rows)
    C.write_csv(os.path.join(out, 'delta_site.csv'),
                meta_h + ['method', 'target', 'k', 'delta_site', 'lo95', 'hi95', 'n_nan_boot', 'nan_over_5pct'],
                site_rows)
    C.write_csv(os.path.join(out, 'R.csv'),
                meta_h + ['method', 'variant', 'quantity', 'point', 'lo95', 'hi95', 'n_nan_boot', 'nan_over_5pct',
                          'verdict', 'note'], r_rows)
    C.write_csv(os.path.join(out, 'notes.csv'), meta_h + ['note'], note_rows)
    np.savez_compressed(os.path.join(out, 'boot.npz'),
                        **{f"{r['spec']['idx']}__{mt}__{k}": v for r in results for mt in METHODS
                           for k, v in r[mt]['boot'].items()})


def summarise(out):
    """Per setting x backbone x head x method: R and verdict per source, count of same_scale (no averaging)."""
    import csv
    rows = [r for r in csv.DictReader(open(os.path.join(out, 'R.csv'))) if r['quantity'] == 'R']
    cells = {}
    for r in rows:
        cells.setdefault((r['setting'], r['backbone'], r['head'], r['method'], r['variant']), []).append(r)
    srows = []
    for key, rs in cells.items():
        vals = [float(r['point']) for r in rs if r['point'] not in ('', 'nan')]
        srows.append(list(key) + [
            '; '.join(f"{r['source']}{'*' if r['fgadr_source'] == 'True' else ''}: {float(r['point']):.2f} "
                      f"[{float(r['lo95']):.2f}, {float(r['hi95']):.2f}] {r['verdict']}"
                      if r['point'] not in ('', 'nan') else f"{r['source']}: {r['verdict']}" for r in rs),
            sum(r['verdict'].startswith('same_scale') for r in rs), len(rs),
            np.median(vals) if vals else np.nan])
    C.write_csv(os.path.join(out, 'summary_cells.csv'),
                ['setting', 'backbone', 'head', 'method', 'variant', 'per_source (FGADR source *)',
                 'n_same_scale', 'n_models', 'median_R_descriptive'], srows)


def synthetic_model(spec, rng):
    """Random scores and labels in the real structure (sizes, grade imbalance)."""
    def fake(n):
        y = rng.choice(K, n, p=[0.45, 0.15, 0.2, 0.1, 0.1])
        return y + rng.normal(0, 0.8, n) * 0.6 + rng.normal(0, 0.3), y
    E, yC = fake(1593)
    yE = np.clip(yC + rng.choice([-1, 0, 1], 1593, p=[0.15, 0.7, 0.15]), 0, 4)
    tgt = {t: fake(n) for t, n in [('APTOS', 3662), ('DEEPDR', 2000), ('FGADR', 1842), ('IDRID', 510),
                                   ('MESSIDOR', 1744)] if t != spec['source']}
    yS = rng.choice(K, 103, p=[0.6, 0.02, 0.2, 0.1, 0.08])  # sparse grade 1 -> unestimable boundaries
    src = None if spec['kind'] == 'multisource' else (yS + rng.normal(0, 0.5, 103), yS)
    return dict(src=src, src_info=[[spec['idx'], 'SYN', 'crossval', 103, 0]] if src else [], tgt=tgt,
                rldr=(E, yC, yE), notes=['synthetic'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'run_retfound', 'synthetic'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--procs', type=int, default=33)
    ap.add_argument('--n_boot', type=int, default=C.N_BOOT)
    a = ap.parse_args()
    C.check_env()
    C.check_prereg()
    t0 = C.now()
    specs = model_specs()
    if a.stage == 'synthetic':
        assert a.out and not a.out.startswith(C.OUT)
        out = a.out
        os.makedirs(out, exist_ok=True)
        rng = np.random.default_rng(7)
        pick = [specs[0], specs[3], specs[30], specs[31]]
        jobs = [(s, synthetic_model(s, rng), a.n_boot, [99, s['idx']]) for s in pick]
    else:
        assert a.out is None and a.n_boot == C.N_BOOT
        out = os.path.join(C.OUT, 'task2') if a.stage == 'run' else os.path.join(C.OUT, 'task2', 'retfound')
        C.lock(out, True)
        pick = specs[:32] if a.stage == 'run' else specs[32:]
        jobs = [(s, load_model(s), a.n_boot, [C.SEED, 2, s['idx']]) for s in pick]
    with Pool(min(a.procs, len(jobs))) as pool:
        results = pool.map(run_model, jobs, chunksize=1)
    write(results, out, a.n_boot)
    summarise(out)
    C.manifest(out, t0, dict(n_boot=a.n_boot, models=[s['run'] for s in pick],
                             seed='[20261001, 2, model idx]' if a.stage != 'synthetic' else 'synthetic'))
    print('done', C.now())


if __name__ == '__main__':
    main()
