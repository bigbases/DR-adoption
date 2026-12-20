"""public_sites tasks 4 and 6 (copy of robust_tidy_resnet50_vit.py; only change: the RETFound column is filled, not left empty): robustness table (9 pre-registered rows + S1 auxiliary rows 3s, 8s, 9s) and tidy CSVs.
Reads only public_sites_v1 task outputs (and reference_standard task2/summary_cells.csv for row 4). Never averages across backbones.

  $E python analysis/robust_tidy_resnet50_vit.py run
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

import numpy as np

import lib_public as C  # noqa: E402

G = dict(out=C.OUT, synthetic=False)
COLS = [('resnet50', 'ce'), ('resnet50', 'coral'), ('vit', 'ce'), ('vit', 'coral'), ('retfound', 'ce'),
        ('retfound', 'coral')]
REFSTD_CELLS = os.path.join(C.SSD, 'results', 'reference_standard', 'task2', 'summary_cells.csv')
TIDY = ['model_type', 'backbone', 'head', 'train_site_or_heldout', 'target', 'method', 'label_amount', 'metric',
        'estimate', 'lo', 'hi', 'ci_type', 'n_units', 'fgadr_flag']


def rd(*p):
    return C.read_csv(os.path.join(G['out'], *p))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def pick(rows, **kw):
    out = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in kw.items())]
    return out


# ------------------------------------------------------------------ task 4
def crit(kind, est, lo, hi, extra=None):
    """-> 'yes' / 'no' / 'not estimable' / 'descriptive only'"""
    if kind == 'describe':
        return 'descriptive only'
    if kind in ('lo>0', 'not_lo>0', 'hi<0_all') and not (np.isfinite(lo) and np.isfinite(hi)):
        return 'not estimable'
    if kind == 'lo>0':
        return 'yes' if lo > 0 else 'no'
    if kind == 'not_lo>0':
        return 'yes' if not lo > 0 else 'no'
    if kind == 'hi<0_all':
        return 'yes' if all(h < 0 for h in extra) else 'no'
    if kind == 'est<0.8':
        return 'not estimable' if not np.isfinite(est) else ('yes' if est < 0.8 else 'no')
    if kind == 'category':
        return extra if extra else 'not estimable'
    raise ValueError(kind)


def task4():
    t1 = rd('task1', 'summary', 'per_cell.csv')
    t2 = rd('task2', 'coefs_per_cell.csv')
    t3r = rd('task3', 'rl_per_cell.csv')
    t3d = rd('task3', 'ddr_per_cell.csv')
    t5 = rd('task5', 'per_cell.csv')
    if G['synthetic']:
        rng = np.random.default_rng(0)
        refstd = [dict(setting='S1', backbone=b, head=h, method='M2', variant='main', n_same_scale=str(rng.integers(0, 6)),
                    n_models='5') for b, h in COLS[:4]]
    else:
        refstd = C.read_csv(REFSTD_CELLS)
    rows = []

    def add(rid, concl, setting, kind, getter, value_desc, note=''):
        cells = {}
        for bb, hd in COLS:
            if False:   # public_sites: RETFound column filled (public_sites_v1 left it empty)
                cells[(bb, hd)] = dict(status='empty (filled by public_sites)')
                continue
            if setting in ('S2', 'S3') and hd == 'coral':
                cells[(bb, hd)] = dict(status='not applicable')
                continue
            g = getter(setting, bb, hd)
            if g is None:
                cells[(bb, hd)] = dict(status='no result')
                continue
            est, lo, hi, extra = g
            cells[(bb, hd)] = dict(status='ok', estimate=est, lo=lo, hi=hi, met=crit(kind, est, lo, hi, extra),
                                   extra=extra)
        ref = cells[('resnet50', 'ce')]
        for (bb, hd), c in cells.items():
            r = dict(row=rid, conclusion=concl, value=value_desc, criterion=kind, setting=setting, backbone=bb,
                     head=hd, note=note)
            if c['status'] != 'ok':
                r.update(status=c['status'])
            else:
                r.update(status='ok', estimate=c['estimate'], lo=c['lo'], hi=c['hi'], criterion_met=c['met'])
                if kind == 'describe':
                    r['judgement'] = 'descriptive only'
                elif (bb, hd) == ('resnet50', 'ce'):
                    r['judgement'] = 'reference column'
                elif ref['status'] != 'ok' or 'not estimable' in (ref['met'], c['met']):
                    r['judgement'] = 'not estimable'
                else:
                    r['judgement'] = 'same' if c['met'] == ref['met'] else 'differs'
            rows.append(r)

    def g_t2(feat):
        def g(s, bb, hd):
            x = pick(t2, set='Retinal-Lesions', setting=s, backbone=bb, head=hd, subset='without FGADR-trained', feature=feat)
            return (f(x[0]['beta_std']), f(x[0]['lo']), f(x[0]['hi']), None) if x else None
        return g

    def g_t1(strategy, metric, label, group, subset):
        def g(s, bb, hd):
            x = pick(t1, setting=s, backbone=bb, head=hd, target_group=group, subset=subset, strategy=strategy,
                     metric=metric, label=label)
            return (f(x[0]['estimate']), f(x[0]['lo']), f(x[0]['hi']), None) if x else None
        return g

    def g_t1_mauc(s, bb, hd):
        xs = {L: pick(t1, setting=s, backbone=bb, head=hd, target_group='GDRBench', subset='without FGADR',
                      strategy='M5b', metric='d_mauc', label=L) for L in ('k1', 'k5', 'k10', 'k20')}
        if not all(xs.values()):
            return None
        k20 = xs['k20'][0]
        return f(k20['estimate']), f(k20['lo']), f(k20['hi']), [f(v[0]['hi']) for v in xs.values()]

    def g_refstd(s, bb, hd):
        x = pick(refstd, setting=s, backbone=bb, head=hd, method='M2', variant='main')
        if not x:
            return None
        n = int(x[0]['n_same_scale'])
        return n / int(x[0]['n_models']), np.nan, np.nan, 'same_scale' if n >= 3 else 'smaller'

    def g_t3(tab, subset, dtype=None, variant=None):
        def g(s, bb, hd):
            kw = dict(setting=s, backbone=bb, head=hd, subset=subset, judge='M2', label='k20', quantity='dD')
            if dtype:
                kw['D_type'] = dtype
            if variant:
                kw['count_variant'] = variant
            x = pick(tab, **kw)
            return (f(x[0]['estimate']), f(x[0]['lo']), f(x[0]['hi']), None) if x else None
        return g

    def g_t5(group, subset):
        def g(s, bb, hd):
            x = pick(t5, setting=s, backbone=bb, head=hd, target_group=group, subset=subset, method='M2',
                     label='k20', rule='main', quantity='check_minus_adjust')
            return (f(x[0]['estimate']), f(x[0]['lo']), f(x[0]['hi']), x[0]['verdict']) if x else None
        return g

    def g_t8(s, bb, hd):
        x = g_t1('T0', 'success', 'k20', 'GDRBench', 'without FGADR')(s, bb, hd)
        m2 = g_t1('M2', 'success', 'k20', 'GDRBench', 'without FGADR')(s, bb, hd)
        return None if x is None else (x[0], x[1], x[2], None if m2 is None else f'M2 attainment {m2[0]:.3f}')

    add('1', 'tracks HE area within grade', 'S1', 'lo>0', g_t2('area_HE'), 'task 2 RL area_HE, mean of the 4 non-FGADR S1')
    add('2', 'does not track NV area', 'S1', 'not_lo>0', g_t2('area_NV'), 'task 2 RL area_NV, same mean')
    for L in ('k20', 'half'):
        add(f'3-{L}', 'S2 M2 gain', 'S2', 'lo>0', g_t1('M2', 'd_bacc', L, 'GDRBench', 'without FGADR'),
            f'task 1 M2 - M0 bAcc {L}, GDRBench (without FGADR) mean')
        add(f'3-DDR-{L}', 'S2 M2 gain (DDR)', 'S2', 'lo>0', g_t1('M2', 'd_bacc', L, 'DDR', 'with FGADR'),
            f'task 1 M2 - M0 bAcc {L}, DDR mean of 6 models')
        add(f'3s-{L}', '(auxiliary) S1 M2 gain', 'S1', 'lo>0', g_t1('M2', 'd_bacc', L, 'GDRBench', 'without FGADR'),
            f'task 1 M2 - M0 bAcc {L}, S1 GDRBench (without FGADR) mean')
    if True:
        add('4', 'reference_standard R', 'S1', 'category', g_refstd, 'reference_standard summary_cells S1 M2 main, same_scale ≥ 3/5',
            note='post hoc rule: set after the reference_standard results were seen')
    add('5a', 'S1 D(M0) − D(M2) (RL)', 'S1', 'lo>0', g_t3(t3r, 'without FGADR-trained', dtype='D4'),
        'task 3 RL dD(M2) k20, mean without FGADR-trained, 4 thresholds')
    add('5b', 'S1 D(M0) − D(M2) (DDR)', 'S1', 'lo>0', g_t3(t3d, 'without FGADR-trained', dtype='D3', variant='components'),
        'task 3 DDR dD(M2) k20, mean without FGADR-trained, 3 thresholds')
    add('6-RL', 'S2 D change (RL)', 'S2', 'describe', g_t3(t3r, 'all models', dtype='D4'), 'task 3 RL dD(M2) k20, lodo-RLDR')
    add('6-DDR', 'S2 D change (DDR)', 'S2', 'describe', g_t3(t3d, 'all models', dtype='D3', variant='components'),
        'task 3 DDR dD(M2) k20, mean of 6')
    add('7', 'S2 M5b retraining mAUC change', 'S2', 'hi<0_all', g_t1_mauc,
        'task 1 M5b - pre-retraining mAUC, GDRBench (without FGADR) mean; estimate k20, rule: upper bound < 0 for all k1-k20')
    add('8', 'target reached with 20 per grade', 'S2', 'est<0.8', g_t8, 'task 1 T0 k20 attainment, GDRBench (without FGADR) mean')
    add('8s', '(auxiliary) S1 target reached with 20 per grade', 'S1', 'est<0.8', g_t8, 'task 1 T0 k20 attainment, S1 GDRBench (without FGADR) mean')
    add('9', 'task 5 main comparison', 'S2', 'category', g_t5('GDRBench', 'without FGADR'),
        'task 5 M2 k20 (check - always adjust) verdict, GDRBench (without FGADR) mean')
    add('9s', '(auxiliary) S1 task 5 main comparison', 'S1', 'category', g_t5('GDRBench', 'without FGADR'),
        'task 5 S1 M2 k20 (check - always adjust) verdict')
    diff = [r for r in rows if r.get('judgement') == 'differs']
    return rows, diff


# ------------------------------------------------------------------ task 6
def fl_cell(subset):
    return subset


def tidy_t1(metrics, extra_labels=None):
    out = []
    for r in rd('task1', 'summary', 'per_target.csv'):
        if r['metric'] in metrics:
            out.append(dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'],
                            train_site_or_heldout=r['source'], target=r['target'], method=r['strategy'],
                            label_amount=r['label'], metric=r['metric'], estimate=r['estimate'], lo=r['lo'],
                            hi=r['hi'], ci_type='split_inclusive', n_units=r['n_units'],
                            fgadr_flag=r['target'] == 'FGADR' or r['source'] == 'FGADR', level='target',
                            lo_image_only=r['lo_image_only'], hi_image_only=r['hi_image_only'],
                            width_ratio=r['width_ratio'], verdict=r['verdict'], note=r['note']))
    for r in rd('task1', 'summary', 'per_cell.csv'):
        if r['metric'] in metrics:
            out.append(dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'],
                            train_site_or_heldout='mean', target=r['target_group'], method=r['strategy'],
                            label_amount=r['label'], metric=r['metric'], estimate=r['estimate'], lo=r.get('lo', ''),
                            hi=r.get('hi', ''), ci_type='split_inclusive' if r.get('lo') else 'point',
                            n_units=r.get('n_units', ''), fgadr_flag=r['subset'], level='cell',
                            n_targets=r['n_targets'], lo_image_only=r.get('lo_image_only', ''),
                            hi_image_only=r.get('hi_image_only', ''), width_ratio=r.get('width_ratio', ''),
                            verdict=r.get('verdict', ''), note=r.get('note', '')))
    return out


def tidy_t2():
    out = []
    for r in rd('task2', 'coefs_per_model.csv'):
        out.append(dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'],
                        train_site_or_heldout=r['source'], target=r['set'], method='score', label_amount='',
                        metric=r['feature'], estimate=r['beta_std'], lo=r['lo'], hi=r['hi'], ci_type='image',
                        n_units='', fgadr_flag=r['fgadr_trained'], level='model', variant=r['variant'],
                        verdict=r['verdict']))
    for r in rd('task2', 'coefs_per_cell.csv'):
        out.append(dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'],
                        train_site_or_heldout=r['sources'], target=r['set'], method='score', label_amount='',
                        metric=r['feature'], estimate=r['beta_std'], lo=r['lo'], hi=r['hi'], ci_type='image',
                        n_units='', fgadr_flag=r['subset'], level='cell', variant=r['variant'],
                        n_targets=r['n_models'], verdict=r['verdict']))
    return out


def tidy_t3():
    out = []
    for fn, st in (('rl_per_job.csv', 'Retinal-Lesions'), ('ddr_per_job.csv', 'DDR')):
        for r in rd('task3', fn):
            for q in ('D', 'dD'):
                if r.get(q, '') == '' or (q == 'dD' and r['judge'] not in ('M2', 'M3', 'M4b', 'M5b')):
                    continue
                out.append(dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'],
                                train_site_or_heldout=r['source'], target=st, method=r['judge'],
                                label_amount=r['label'], metric=f"{q}_{r['D_type']}", estimate=r[q],
                                lo=r[f'{q}_lo'], hi=r[f'{q}_hi'], ci_type='split_inclusive',
                                n_units=r.get(f'{q}_n_units', ''), fgadr_flag=r['fgadr_trained'], level='model',
                                variant=r.get('count_variant', ''), lo_image_only=r.get(f'{q}_lo_image_only', ''),
                                hi_image_only=r.get(f'{q}_hi_image_only', ''),
                                n_units_with=r.get(f'{q}_n_units_with', ''),
                                boot_dropped=r.get(f'{q}_boot_dropped', ''),
                                verdict=r.get('verdict', '') if q == 'dD' else ''))
    for fn in ('rl_per_cell.csv', 'ddr_per_cell.csv'):
        for r in rd('task3', fn):
            out.append(dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'],
                            train_site_or_heldout=r['sources'], target=r['set'], method=r['judge'],
                            label_amount=r['label'], metric=f"{r['quantity']}_{r['D_type']}", estimate=r['estimate'],
                            lo=r['lo'], hi=r['hi'], ci_type='split_inclusive', n_units='', fgadr_flag=r['subset'],
                            level='cell', variant=r.get('count_variant', ''), n_targets=r['n_jobs'],
                            boot_dropped=r['boot_dropped'], verdict=r.get('verdict', '')))
    return out


def tidy_dca():
    out = []
    for fn, lvl in (('curves_per_target.csv', 'target'), ('curves_per_cell.csv', 'cell')):
        for r in rd('task1', 'summary', fn):
            pts = [k for k in r if k.startswith('pt_')]
            for k in pts:
                out.append(dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'],
                                train_site_or_heldout=r.get('source', 'mean'),
                                target=r.get('target', r.get('target_group')), method=r['strategy'],
                                label_amount=r['label'], metric=f'net_benefit@{k[3:]}', estimate=r[k], lo='', hi='',
                                ci_type='point', n_units='',
                                fgadr_flag=r.get('subset', r.get('target') == 'FGADR' or r.get('source') == 'FGADR'),
                                level=lvl, threshold=k[3:], main_range=0.05 <= float(k[3:]) <= 0.30))
    return out + tidy_t1({'nb_0.05', 'nb_0.1', 'nb_0.2', 'dnb_0.05', 'dnb_0.1', 'dnb_0.2'})


def tidy_t5():
    out = []
    for r in rd('task5', 'per_target.csv'):
        out.append(dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'],
                        train_site_or_heldout=r['source'], target=r['target'], method=r['method'],
                        label_amount=r['label'], metric=f"{r['quantity']}|{r['rule']}", estimate=r['estimate'],
                        lo=r['lo'], hi=r['hi'], ci_type='split_inclusive', n_units=r['n_units'],
                        fgadr_flag=r['target'] == 'FGADR' or r['source'] == 'FGADR', level='target',
                        verdict=r['verdict']))
    for r in rd('task5', 'per_cell.csv'):
        out.append(dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'],
                        train_site_or_heldout='mean', target=r['target_group'], method=r['method'],
                        label_amount=r['label'], metric=f"{r['quantity']}|{r['rule']}", estimate=r['estimate'],
                        lo=r['lo'], hi=r['hi'], ci_type='split_inclusive', n_units='', fgadr_flag=r['subset'],
                        level='cell', n_targets=r['n_targets'], verdict=r['verdict'],
                        agreement_rate=r.get('agreement_rate', ''), adjust_rate=r.get('adjust_rate', ''),
                        n_not_checkable=r.get('n_not_checkable', ''), sens_check=r.get('sens_check', ''),
                        spec_check=r.get('spec_check', '')))
    return out


COL_DOC = """# public_sites tidy CSV columns (same format as public_sites_v1, RETFound added)

Common columns:
- model_type: S1 (single-source ERM) / S2 (GDRNet lodo) / S3 (GDRNet all6)
- backbone, head: backbone (resnet50, vit, retfound), head (ce, coral). No row averages over backbones.
- train_site_or_heldout: S1 training site, S2 lodo-<left-out site>, S3 all6. Cell rows: 'mean' or the list of averaged sources.
- target: target site (6 GDRBench sites, DDR, DDRs) or, for cell rows, the target group (GDRBench, GDRBench_seen, DDR, DDRs, Retinal-Lesions).
- method: M0, M1, M1q, M2 (main text), M3, M4, M4b, M5, M5b, T0, P0/P5/P5b (threshold rules), all (refer all), pre (before retraining),
  score (task 2), rater (task 3: EyePACS, M0, M2, ...).
- label_amount: none, k1, k5, k10, k20, half (task 3 DDR: remaining = all remaining candidates), insample.
- metric: bacc, d_bacc (method - M0), sens, spec, d_sens, d_spec, success (share of units reaching the target), mauc, d_mauc (after - before retraining),
  nb_<pt>, dnb_<pt> (- P0), net_benefit@<pt>, task 2 feature names, task 3 D_D4 / D_D3 / dD_D4 / dD_D3,
  task 5 <quantity>|<rule> (check_minus_adjust, check_minus_fixed, check, adjust, fixed; main, aux1, aux2).
- estimate, lo, hi: point estimate, 95% percentile interval.
- ci_type: split_inclusive (main text; units resampled x image weights), image (images only), point (point estimate only).
- n_units: number of units (split x draw; half and label-free methods: split; DDR: draw).
- fgadr_flag: target rows: FGADR target or FGADR-trained (True = appendix); cell rows: the group (with / without FGADR, with / without FGADR-trained, all models).
Other columns: level (target/model/cell), lo_image_only/hi_image_only/width_ratio (image-only interval and width ratio), verdict, note,
n_targets, variant (task 2/3 DDR count definition), boot_dropped, threshold/main_range (decision curve).
"""


def task6(t4rows):
    folder = os.path.join(G['out'], 'task6')
    files = {
        'table1.csv': tidy_t1({'bacc', 'd_bacc'}),
        'fig2_tracking.csv': tidy_t2(),
        'fig5_distance.csv': tidy_t3(),
        'table3.csv': tidy_t1({'mauc', 'd_mauc'}) + [
            dict(model_type=r['setting'], backbone=r['backbone'], head=r['head'], train_site_or_heldout=r['source'],
                 target=r['target'], method=r['method'], label_amount='insample', metric='bacc_insample',
                 estimate=r['bacc_insample'], lo='', hi='', ci_type='point', n_units='',
                 fgadr_flag=r['target'] == 'FGADR' or r['source'] == 'FGADR', level='target')
            for r in rd('task1', 'summary', 'insample_per_target.csv')] +
            [r for r in tidy_t1({'bacc'}) if r['label_amount'] == 'insample'],
        'fig6_referral.csv': tidy_t1({'sens', 'spec', 'd_sens', 'd_spec', 'success'}),
        'fig6_dca.csv': tidy_dca(),
        'check.csv': tidy_t5(),
    }
    for fn, rows in files.items():
        keys = TIDY + sorted({k for r in rows for k in r} - set(TIDY))
        C.write_csv(os.path.join(folder, fn), rows, keys)
    C.write_csv(os.path.join(folder, 'table4_robustness.csv'), t4rows)
    open(os.path.join(folder, 'README_columns.md'), 'w').write(COL_DOC)
    return {fn: len(r) for fn, r in files.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=C.OUT)
    a = ap.parse_args()
    C.check_prereg()
    if a.stage == 'synthetic':
        assert not a.out.startswith(C.SSD)
        G.update(out=a.out, synthetic=True)
    else:
        assert a.out == C.OUT
    for t in ('task4', 'task6'):
        C.take_lock(os.path.join(G['out'], t), synthetic=G['synthetic'])
    t0 = C.now()
    rows, diff = task4()
    C.write_csv(os.path.join(G['out'], 'task4', 'robustness.csv'), rows)
    C.write_csv(os.path.join(G['out'], 'task4', 'differs_from_resnet50_ce.csv'), diff or [dict(note='none')])
    n = task6(rows)
    info = dict(start=t0, end=C.now(), prereg_sha256=C.PREREG_SHA, script_sha256=C.sha(os.path.abspath(__file__)),
                tidy_rows=n, n_differs=len(diff),
                refstd_cells_sha256=None if G['synthetic'] else C.sha(REFSTD_CELLS),
                post_hoc='row 4 rule (same_scale >= 3 of 5) was set after seeing reference_standard results')
    for t in ('task4', 'task6'):
        json.dump(info, open(os.path.join(G['out'], t, 'manifest.json'), 'w'), indent=1)
    print('task4/6 done', n, 'differs', len(diff))


if __name__ == '__main__':
    main()
