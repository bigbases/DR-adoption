"""E26 task 3 (CPU, threads 1): E17 task 2 (lodo-RLDR R), E21 stage 2 (NMC) and E22 task 1 for one seed's models,
original code imported unchanged (only model lists and folders replaced); then `collect` builds the seed tables.

  $E python experiments/E26_seed/e26_other.py e17 <seed>
  $E python experiments/E26_seed/e26_other.py e21 <seed> q1|q3
  $E python experiments/E26_seed/e26_other.py e22 <seed>
  $E python experiments/E26_seed/e26_other.py collect
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import csv
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
for d in ('E17_boundary_evidence', 'E18_final', 'E21_nmc', 'E22_diag', 'E23_lastlayer', 'E24_lastlayer_all',
          'E25_finetune'):
    sys.path.insert(0, os.path.join(PROJ, 'experiments', d))

A = DR_OUT + '/analyses'
OUT = f'{A}/E26'
DATE = '20261013'
SIX = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
E26_PREREG_SHA = '9420e28dbec7880d46dadd3f16803cabe2e045d211a092907621c66a664fd914'


def outputs(seed):
    return f'{OUT}/outputs/s{seed}'


def check():
    import e21_common as C21
    assert C21.sha(f'{OUT}/README_prereg_frozen.md') == E26_PREREG_SHA
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''


# ------------------------------------------------------------------ E17 task 2 (as E20)
def run_e17(seed):
    import boundary_shift as BS
    C = BS.C
    C.check_env()
    C.check_prereg()
    BS.E14_O = outputs(seed)
    s = BS.model_specs()[30]
    assert s['idx'] == 30 and s['run'] == '20260901_GDRNet_ce_resnet50_lodo-RLDR'
    s = dict(s, kind='e14', run=f'{DATE}_GDRNet_ce_resnet50_lodo-RLDR')
    out = f'{OUT}/e17_s{seed}'
    C.lock(out, True)
    t0 = C.now()
    d = BS.load_model(s)
    res = BS.run_model((s, d, C.N_BOOT, [C.SEED, 2, s['idx']]))
    BS.write([res], out, C.N_BOOT)
    BS.summarise(out)
    C.manifest(out, t0, dict(seed_model=seed, seed=[C.SEED, 2, 30], e14_outputs=BS.E14_O))


# ------------------------------------------------------------------ E21 stage 2
def run_e21(seed, stage):
    import s2_analysis as S2A
    out = f'{OUT}/e21_s{seed}'
    S2A.E14_OUT = outputs(seed)
    S2A.S2 = out
    S2A.G['out'] = out

    def model_list():
        ms = [dict(run=f'{DATE}_GDRNet_ce_resnet50_lodo-{t}', setting='S2', backbone='resnet50', head='ce',
                   source=f'lodo-{t}', fgadr=False) for t in SIX]
        return ms + [dict(run=f'{DATE}_GDRNet_ce_resnet50_all6', setting='S3', backbone='resnet50', head='ce',
                          source='all6', fgadr=False)]
    S2A.model_list = model_list
    os.makedirs(out, exist_ok=True)
    # load_data reads <S2>/task0/images_final.csv (sha256-checked): link the E21 stage-2 data folder, read only
    if not os.path.exists(os.path.join(out, 'task0')):
        os.symlink(f'{A}/E21/stage2/task0', os.path.join(out, 'task0'))
    sys.argv = ['s2_analysis.py', stage, '--procs', '21', '--out', out]
    S2A.main()


# ------------------------------------------------------------------ E22 task 1 (locked from probabilities)
def run_e22(seed):
    import e21_common as C21
    import s2_analysis as S2A
    import diag as D22
    import fix_locked_20261013 as FX
    out = f'{OUT}/e22_s{seed}'
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, 'ran.json')
    assert not os.path.exists(p)
    json.dump(dict(start=C21.now(), prereg_sha256=E26_PREREG_SHA), open(p, 'w'))
    pi = f'{OUT}/e18_s{seed}/task1/per_image'
    paths = [os.path.join(pi, f) for f in sorted(os.listdir(pi))
             if f.endswith('.npz') and '__DDRs' not in f and not (f.startswith('S3') and not f.endswith('__DDR.npz'))]
    res = []
    for path in paths:
        m, t1, _ = FX.job(path)
        res.append((m, t1, {}, {}))
    S2A.E14_OUT = outputs(seed)
    data = S2A.load_data()
    sd = S2A.build_set('main', data)
    for t, st in [(f'lodo-{t}', 'S2') for t in SIX] + [('all6', 'S3')]:
        run = f'{DATE}_GDRNet_ce_resnet50_{t}'
        E, P2, pred0 = (a[sd['idx']] for a in S2A.load_scores(run, data))
        pos = sd['y'] >= 2
        t1, _, _ = D22.job_core(pos, {'E': E, 'P2': P2}, pred0 >= 2, P2, sd['W1'], {}, sd['W2'], {}, None)
        res.append((dict(setting=st, backbone='resnet50', head='ce', source=t, target='NMC', set='main',
                         fgadr_trained=False), t1, {}, {}))
    C21.write_csv(os.path.join(out, 'diag_site.csv'), D22.site_rows(res))
    print('e22 done', len(res))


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
        return {'e18': f'{A}/E18', 'e17': f'{A}/E17/task2/resnet50_s2', 'e21': f'{A}/E21/stage2',
                'e22': f'{A}/E22/correction_20261013/diag_site_corrected.csv'}[kind]
    return {'e18': f'{OUT}/e18_s{seed}', 'e17': f'{OUT}/e17_s{seed}', 'e21': f'{OUT}/e21_s{seed}',
            'e22': f'{OUT}/e22_s{seed}/diag_site.csv'}[kind]


def conclusions(seed):
    rows = []
    e18 = folder(seed, 'e18')
    t1 = rd(f'{e18}/task1/summary/per_cell.csv')

    def t1row(name, strat, metric, label, group, subset, rule):
        r = pick(t1, setting='S2', backbone='resnet50', head='ce', target_group=group, subset=subset, strategy=strat,
                 metric=metric, label=label)
        lo, hi, est = f(r['lo']), f(r['hi']), f(r['estimate'])
        rows.append(dict(conclusion=name, seed=seed, estimate=est, lo=lo, hi=hi, judgement=rule(est, lo, hi)))
    gain = lambda e, lo, hi: '이득' if lo > 0 else ('손해' if hi < 0 else '차이 불명확')  # noqa: E731
    for lab in ('k20', 'half'):
        t1row(f'E18-1a M2 이득 GDRBench(FGADR 제외) {lab}', 'M2', 'd_bacc', lab, 'GDRBench', 'FGADR 제외', gain)
        t1row(f'E18-1a M2 이득 DDR {lab}', 'M2', 'd_bacc', lab, 'DDR', 'FGADR 포함', gain)
    his = [f(pick(t1, setting='S2', backbone='resnet50', head='ce', target_group='GDRBench', subset='FGADR 제외',
                  strategy='M5b', metric='d_mauc', label=k)['hi']) for k in ('k1', 'k5', 'k10', 'k20')]
    t1row('E18-1b M5b 재학습 mAUC 변화(k1–k20 모두 상한 < 0)', 'M5b', 'd_mauc', 'k20', 'GDRBench', 'FGADR 제외',
          lambda e, lo, hi: '순서 낮춤' if all(h < 0 for h in his) else '아님')
    t1row('E18-1c T0 k20 목표 달성률 < 0.8', 'T0', 'success', 'k20', 'GDRBench', 'FGADR 제외',
          lambda e, lo, hi: '0.8 미만' if e < 0.8 else '0.8 이상')
    rl = rd(f'{e18}/task3/rl_per_cell.csv')
    dd = rd(f'{e18}/task3/ddr_per_cell.csv')
    for name, tab, extra, dt in (('RL(lodo-RLDR)', rl, {}, 'D4'), ('DDR', dd, {'count_variant': 'components'}, 'D3')):
        m0 = pick(tab, setting='S2', backbone='resnet50', head='ce', subset='모델 전체', judge='M0', label='none',
                  D_type=dt, quantity='D', **extra)
        m2 = pick(tab, setting='S2', backbone='resnet50', head='ce', subset='모델 전체', judge='M2', label='k20',
                  D_type=dt, quantity='D', **extra)
        d2 = pick(tab, setting='S2', backbone='resnet50', head='ce', subset='모델 전체', judge='M2', label='k20',
                  D_type=dt, quantity='dD', **extra)
        rows.append(dict(conclusion=f'E18-3 D(M0) {name}', seed=seed, estimate=f(m0['estimate']), lo=f(m0['lo']),
                         hi=f(m0['hi']), judgement='(기술)'))
        rows.append(dict(conclusion=f'E18-3 D(M2 k20) {name}', seed=seed, estimate=f(m2['estimate']), lo=f(m2['lo']),
                         hi=f(m2['hi']), judgement='(기술)'))
        rows.append(dict(conclusion=f'E18-3 dD = D(M0) − D(M2) {name}', seed=seed, estimate=f(d2['estimate']),
                         lo=f(d2['lo']), hi=f(d2['hi']), judgement=d2['verdict']))
    t5 = rd(f'{e18}/task5/per_cell.csv')
    for g, sub in (('GDRBench', 'FGADR 제외'), ('DDR', '-')):
        r = pick(t5, setting='S2', backbone='resnet50', head='ce', target_group=g, subset=sub, method='M2', label='k20',
                 rule='main', quantity='check_minus_adjust')
        rows.append(dict(conclusion=f'E18-5 점검 − 항상 조정 {g}', seed=seed, estimate=f(r['estimate']), lo=f(r['lo']),
                         hi=f(r['hi']), judgement=r['verdict']))
    rr = pick(rd(f'{folder(seed, "e17")}/R.csv'), quantity='R', method='M2', variant='main')
    rows.append(dict(conclusion='E17 R (lodo-RLDR, M2)', seed=seed, estimate=f(rr['point']), lo=f(rr['lo95']),
                     hi=f(rr['hi95']), judgement=rr['verdict']))
    e21 = folder(seed, 'e21')
    q1, q3, ck = rd(f'{e21}/nmc_q1.csv'), rd(f'{e21}/nmc_q3.csv'), rd(f'{e21}/nmc_check.csv')
    for st, sub in (('S2', 'lodo 6개 평균'), ('S3', 'all6')):
        for met in ('sens', 'spec', 'rbacc'):
            r = pick(q1, model_type=st, backbone='resnet50', head='ce', train_site_or_heldout=sub, set='main', level='group',
                     metric=met)
            rows.append(dict(conclusion=f'E21 locked 의뢰 {met} {st}', seed=seed, estimate=f(r['estimate']), lo=f(r['lo']),
                             hi=f(r['hi']), judgement='(기술)'))
        r = pick(q3, model_type=st, backbone='resnet50', head='ce', train_site_or_heldout=sub, set='main', level='group',
                 method='M2', label_amount='k20', metric='d_rbacc')
        rows.append(dict(conclusion=f'E21 M2 k20 Δ의뢰 bAcc {st}', seed=seed, estimate=f(r['estimate']), lo=f(r['lo']),
                         hi=f(r['hi']), judgement=r['verdict']))
        r = pick(ck, model_type=st, backbone='resnet50', head='ce', train_site_or_heldout=sub, set='main', level='group',
                 label_amount='k20', metric='check_minus_adjust')
        rows.append(dict(conclusion=f'E21 점검 − 항상 조정 k20 {st}', seed=seed, estimate=f(r['estimate']), lo=f(r['lo']),
                         hi=f(r['hi']), judgement=r['verdict']))
    return rows


def site_cat(seed):
    rows = []
    for r in rd(folder(seed, 'e22')):
        if (r['level'] == 'group' and r['score'] == 'E' and r['metric'] == 'spec_at_sens85' and r['backbone'] == 'resnet50'
                and r['head'] == 'ce' and r['model_type'] in ('S2', 'S3') and r['set'] in ('-', 'main')):
            rows.append(dict(model_type=r['model_type'], target=r['target'], seed=seed, category=r['category'],
                             boundary=r['boundary'], spec_at_sens85=f(r['estimate']), lo=f(r['lo']), hi=f(r['hi'])))
    return rows


def collect():
    import e21_common as C21
    allc = [r for s in (42, 43, 44) for r in conclusions(s)]
    by = {}
    for r in allc:
        by.setdefault(r['conclusion'], []).append(r)
    for name, rs in by.items():
        js = {r['judgement'] for r in rs}
        ests = [r['estimate'] for r in rs]
        for r in rs:
            r['robust'] = '(기술)' if js == {'(기술)'} else ('견고' if len(js) == 1 else 'seed에 따라 달라짐')
            r['range_min'], r['range_max'] = min(ests), max(ests)
            r['seed_mean'] = float(np.mean(ests))
    C21.write_csv(f'{OUT}/seed_conclusions.csv', allc)
    sc = [r for s in (42, 43, 44) for r in site_cat(s)]
    by = {}
    for r in sc:
        by.setdefault((r['model_type'], r['target']), []).append(r)
    for k, rs in by.items():
        cats = {r['category'] for r in rs}
        for r in rs:
            r['robust'] = '견고' if len(cats) == 1 and len(rs) == 3 else 'seed에 따라 달라짐'
    C21.write_csv(f'{OUT}/seed_site_category.csv', sc)
    print('collect done', len(allc), len(sc))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'collect':
        collect()
    else:
        check()
        seed = int(sys.argv[2])
        assert seed in (43, 44)
        {'e17': lambda: run_e17(seed), 'e21': lambda: run_e21(seed, sys.argv[3]), 'e22': lambda: run_e22(seed)}[cmd]()
