"""seeds task 3 (CPU, threads 1): reference_standard task 2 (lodo-RLDR R), nmc stage 2 (NMC) and step1_diagnosis task 1 for one seed's models,
original code imported unchanged (only model lists and folders replaced); then `collect` builds the seed tables.

  $E python analysis/robust_seeds.py refstd <seed>
  $E python analysis/robust_seeds.py nmc <seed> q1|q3
  $E python analysis/robust_seeds.py diag <seed>
  $E python analysis/robust_seeds.py collect
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import csv
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = PROJ_ROOT

A = DR_OUT + '/results'
OUT = f'{A}/seeds'
DATE = '20261013'
SIX = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
SEEDS_PREREG_SHA = '9420e28dbec7880d46dadd3f16803cabe2e045d211a092907621c66a664fd914'


def outputs(seed):
    return f'{OUT}/outputs/s{seed}'


def check():
    import nmc_common as NMC
    assert NMC.sha(f'{OUT}/README_prereg_frozen.md') == SEEDS_PREREG_SHA
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''


# ------------------------------------------------------------------ reference_standard task 2 (as reference_standard_resnet50)
def run_refstd(seed):
    import rq4_refstd_ratio as BS
    C = BS.C
    C.check_env()
    C.check_prereg()
    BS.BACKBONES_O = outputs(seed)
    s = BS.model_specs()[30]
    assert s['idx'] == 30 and s['run'] == '20260901_GDRNet_ce_resnet50_lodo-RLDR'
    s = dict(s, kind='backbones', run=f'{DATE}_GDRNet_ce_resnet50_lodo-RLDR')
    out = f'{OUT}/refstd_s{seed}'
    C.lock(out, True)
    t0 = C.now()
    d = BS.load_model(s)
    res = BS.run_model((s, d, C.N_BOOT, [C.SEED, 2, s['idx']]))
    BS.write([res], out, C.N_BOOT)
    BS.summarise(out)
    C.manifest(out, t0, dict(seed_model=seed, seed=[C.SEED, 2, 30], backbones_outputs=BS.BACKBONES_O))


# ------------------------------------------------------------------ nmc stage 2
def run_nmc(seed, stage):
    import rq3_nmc as NMCA
    out = f'{OUT}/nmc_s{seed}'
    NMCA.BACKBONES_OUT = outputs(seed)
    NMCA.S2 = out
    NMCA.G['out'] = out

    def model_list():
        ms = [dict(run=f'{DATE}_GDRNet_ce_resnet50_lodo-{t}', setting='S2', backbone='resnet50', head='ce',
                   source=f'lodo-{t}', fgadr=False) for t in SIX]
        return ms + [dict(run=f'{DATE}_GDRNet_ce_resnet50_all6', setting='S3', backbone='resnet50', head='ce',
                          source='all6', fgadr=False)]
    NMCA.model_list = model_list
    os.makedirs(out, exist_ok=True)
    # load_data reads <S2>/task0/images_final.csv (sha256-checked): link the nmc stage-2 data folder, read only
    if not os.path.exists(os.path.join(out, 'task0')):
        os.symlink(f'{A}/nmc/stage2/task0', os.path.join(out, 'task0'))
    sys.argv = ['rq3_nmc.py', stage, '--procs', '21', '--out', out]
    NMCA.main()


# ------------------------------------------------------------------ step1_diagnosis task 1 (locked from probabilities)
def run_diag(seed):
    import nmc_common as NMC
    import rq3_nmc as NMCA
    import step1_diagnosis as DIAG
    import step1_fix_locked as FX
    out = f'{OUT}/diag_s{seed}'
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, 'ran.json')
    assert not os.path.exists(p)
    json.dump(dict(start=NMC.now(), prereg_sha256=SEEDS_PREREG_SHA), open(p, 'w'))
    pi = f'{OUT}/public_v1_s{seed}/task1/per_image'
    paths = [os.path.join(pi, f) for f in sorted(os.listdir(pi))
             if f.endswith('.npz') and '__DDRs' not in f and not (f.startswith('S3') and not f.endswith('__DDR.npz'))]
    res = []
    for path in paths:
        m, t1, _ = FX.job(path)
        res.append((m, t1, {}, {}))
    NMCA.BACKBONES_OUT = outputs(seed)
    data = NMCA.load_data()
    sd = NMCA.build_set('main', data)
    for t, st in [(f'lodo-{t}', 'S2') for t in SIX] + [('all6', 'S3')]:
        run = f'{DATE}_GDRNet_ce_resnet50_{t}'
        E, P2, pred0 = (a[sd['idx']] for a in NMCA.load_scores(run, data))
        pos = sd['y'] >= 2
        t1, _, _ = DIAG.job_core(pos, {'E': E, 'P2': P2}, pred0 >= 2, P2, sd['W1'], {}, sd['W2'], {}, None)
        res.append((dict(setting=st, backbone='resnet50', head='ce', source=t, target='NMC', set='main',
                         fgadr_trained=False), t1, {}, {}))
    NMC.write_csv(os.path.join(out, 'diag_site.csv'), DIAG.site_rows(res))
    print('diag done', len(res))


# ------------------------------------------------------------------ collect
def rd(p):
    return list(csv.DictReader(open(p)))


def pick(rows, **kw):
    out = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in kw.items())]
    assert len(out) == 1, (kw, len(out))
    return out[0]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def folder(seed, kind):
    if seed == 42:
        return {'public_v1': f'{A}/public_sites_v1', 'refstd': f'{A}/reference_standard/task2/resnet50_s2', 'nmc': f'{A}/nmc/stage2',
                'diag': f'{A}/step1_diagnosis/correction_20261013/diag_site_corrected.csv'}[kind]
    return {'public_v1': f'{OUT}/public_v1_s{seed}', 'refstd': f'{OUT}/refstd_s{seed}', 'nmc': f'{OUT}/nmc_s{seed}',
            'diag': f'{OUT}/diag_s{seed}/diag_site.csv'}[kind]


def conclusions(seed):
    rows = []
    public_v1 = folder(seed, 'public_v1')
    t1 = rd(f'{public_v1}/task1/summary/per_cell.csv')

    def t1row(name, strat, metric, label, group, subset, rule):
        r = pick(t1, setting='S2', backbone='resnet50', head='ce', target_group=group, subset=subset, strategy=strat,
                 metric=metric, label=label)
        lo, hi, est = f(r['lo']), f(r['hi']), f(r['estimate'])
        rows.append(dict(conclusion=name, seed=seed, estimate=est, lo=lo, hi=hi, judgement=rule(est, lo, hi)))
    gain = lambda e, lo, hi: 'gain' if lo > 0 else ('loss' if hi < 0 else 'difference unclear')  # noqa: E731
    for lab in ('k20', 'half'):
        t1row(f'public_v1-1a M2 gain GDRBench (without FGADR) {lab}', 'M2', 'd_bacc', lab, 'GDRBench', 'without FGADR', gain)
        t1row(f'public_v1-1a M2 gain DDR {lab}', 'M2', 'd_bacc', lab, 'DDR', 'with FGADR', gain)
    his = [f(pick(t1, setting='S2', backbone='resnet50', head='ce', target_group='GDRBench', subset='without FGADR',
                  strategy='M5b', metric='d_mauc', label=k)['hi']) for k in ('k1', 'k5', 'k10', 'k20')]
    t1row('public_v1-1b M5b retraining mAUC change (upper bound < 0 for all k1-k20)', 'M5b', 'd_mauc', 'k20', 'GDRBench', 'without FGADR',
          lambda e, lo, hi: 'lowers ordering' if all(h < 0 for h in his) else 'not')
    t1row('public_v1-1c T0 k20 attainment < 0.8', 'T0', 'success', 'k20', 'GDRBench', 'without FGADR',
          lambda e, lo, hi: 'below 0.8' if e < 0.8 else '0.8 or above')
    rl = rd(f'{public_v1}/task3/rl_per_cell.csv')
    dd = rd(f'{public_v1}/task3/ddr_per_cell.csv')
    for name, tab, extra, dt in (('RL(lodo-RLDR)', rl, {}, 'D4'), ('DDR', dd, {'count_variant': 'components'}, 'D3')):
        m0 = pick(tab, setting='S2', backbone='resnet50', head='ce', subset='all models', judge='M0', label='none',
                  D_type=dt, quantity='D', **extra)
        m2 = pick(tab, setting='S2', backbone='resnet50', head='ce', subset='all models', judge='M2', label='k20',
                  D_type=dt, quantity='D', **extra)
        d2 = pick(tab, setting='S2', backbone='resnet50', head='ce', subset='all models', judge='M2', label='k20',
                  D_type=dt, quantity='dD', **extra)
        rows.append(dict(conclusion=f'public_sites_v1-3 D(M0) {name}', seed=seed, estimate=f(m0['estimate']), lo=f(m0['lo']),
                         hi=f(m0['hi']), judgement='(descriptive)'))
        rows.append(dict(conclusion=f'public_sites_v1-3 D(M2 k20) {name}', seed=seed, estimate=f(m2['estimate']), lo=f(m2['lo']),
                         hi=f(m2['hi']), judgement='(descriptive)'))
        rows.append(dict(conclusion=f'public_sites_v1-3 dD = D(M0) − D(M2) {name}', seed=seed, estimate=f(d2['estimate']),
                         lo=f(d2['lo']), hi=f(d2['hi']), judgement=d2['verdict']))
    t5 = rd(f'{public_v1}/task5/per_cell.csv')
    for g, sub in (('GDRBench', 'without FGADR'), ('DDR', '-')):
        r = pick(t5, setting='S2', backbone='resnet50', head='ce', target_group=g, subset=sub, method='M2', label='k20',
                 rule='main', quantity='check_minus_adjust')
        rows.append(dict(conclusion=f'public_v1-5 check - always adjust {g}', seed=seed, estimate=f(r['estimate']), lo=f(r['lo']),
                         hi=f(r['hi']), judgement=r['verdict']))
    rr = pick(rd(f'{folder(seed, "refstd")}/R.csv'), quantity='R', method='M2', variant='main')
    rows.append(dict(conclusion='reference_standard R (lodo-RLDR, M2)', seed=seed, estimate=f(rr['point']), lo=f(rr['lo95']),
                     hi=f(rr['hi95']), judgement=rr['verdict']))
    nmc = folder(seed, 'nmc')
    q1, q3, ck = rd(f'{nmc}/nmc_q1.csv'), rd(f'{nmc}/nmc_q3.csv'), rd(f'{nmc}/nmc_check.csv')
    for st, sub in (('S2', 'lodo mean of 6'), ('S3', 'all6')):
        for met in ('sens', 'spec', 'rbacc'):
            r = pick(q1, model_type=st, backbone='resnet50', head='ce', train_site_or_heldout=sub, set='main', level='group',
                     metric=met)
            rows.append(dict(conclusion=f'nmc locked referral {met} {st}', seed=seed, estimate=f(r['estimate']), lo=f(r['lo']),
                             hi=f(r['hi']), judgement='(descriptive)'))
        r = pick(q3, model_type=st, backbone='resnet50', head='ce', train_site_or_heldout=sub, set='main', level='group',
                 method='M2', label_amount='k20', metric='d_rbacc')
        rows.append(dict(conclusion=f'nmc M2 k20 delta referral bAcc {st}', seed=seed, estimate=f(r['estimate']), lo=f(r['lo']),
                         hi=f(r['hi']), judgement=r['verdict']))
        r = pick(ck, model_type=st, backbone='resnet50', head='ce', train_site_or_heldout=sub, set='main', level='group',
                 label_amount='k20', metric='check_minus_adjust')
        rows.append(dict(conclusion=f'nmc check - always adjust k20 {st}', seed=seed, estimate=f(r['estimate']), lo=f(r['lo']),
                         hi=f(r['hi']), judgement=r['verdict']))
    return rows


def site_cat(seed):
    rows = []
    for r in rd(folder(seed, 'diag')):
        if (r['level'] == 'group' and r['score'] == 'E' and r['metric'] == 'spec_at_sens85' and r['backbone'] == 'resnet50'
                and r['head'] == 'ce' and r['model_type'] in ('S2', 'S3') and r['set'] in ('-', 'main')):
            rows.append(dict(model_type=r['model_type'], target=r['target'], seed=seed, category=r['category'],
                             boundary=r['boundary'], spec_at_sens85=f(r['estimate']), lo=f(r['lo']), hi=f(r['hi'])))
    return rows


def collect():
    import nmc_common as NMC
    allc = [r for s in (42, 43, 44) for r in conclusions(s)]
    by = {}
    for r in allc:
        by.setdefault(r['conclusion'], []).append(r)
    for name, rs in by.items():
        js = {r['judgement'] for r in rs}
        ests = [r['estimate'] for r in rs]
        for r in rs:
            r['robust'] = '(descriptive)' if js == {'(descriptive)'} else ('robust' if len(js) == 1 else 'depends on seed')
            r['range_min'], r['range_max'] = min(ests), max(ests)
            r['seed_mean'] = float(np.mean(ests))
    NMC.write_csv(f'{OUT}/seed_conclusions.csv', allc)
    sc = [r for s in (42, 43, 44) for r in site_cat(s)]
    by = {}
    for r in sc:
        by.setdefault((r['model_type'], r['target']), []).append(r)
    for k, rs in by.items():
        cats = {r['category'] for r in rs}
        for r in rs:
            r['robust'] = 'robust' if len(cats) == 1 and len(rs) == 3 else 'depends on seed'
    NMC.write_csv(f'{OUT}/seed_site_category.csv', sc)
    print('collect done', len(allc), len(sc))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'collect':
        collect()
    else:
        check()
        seed = int(sys.argv[2])
        assert seed in (43, 44)
        {'refstd': lambda: run_refstd(seed), 'nmc': lambda: run_nmc(seed, sys.argv[3]), 'diag': lambda: run_diag(seed)}[cmd]()
