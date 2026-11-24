"""reference_standard task 3 (EyePACS grade as judge of the consensus grade on Retinal-Lesions), task 4 (per_image_lesion / deploy_lesion table for
S2 ResNet-50 CE lodo-RLDR), and the backbones remaining-time estimate.

Stages:
  task3            real data, once (lock task3/ran.json); bootstrap 2,000, seed [20261001, 3]
  task4            reads per_image_lesion task1/ci_per_target.csv and deploy_lesion task3/per_job.csv, once (lock task4/ran.json)
  eta              backbones remaining-time estimate from run logs (no lock; writes eta_<time>.json)
  synthetic        random grades / fake csvs, written to --out (scratch, discarded)
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
import re

import numpy as np

import lib_refstd as C

K = C.K
PER_IMAGE_CI = os.path.join(C.SSD, 'results', 'per_image_lesion', 'task1', 'ci_per_target.csv')
DEPLOY_JOB = os.path.join(C.SSD, 'results', 'deploy_lesion', 'task3', 'per_job.csv')
SENS_T, SPEC_T = 0.85, 0.825


# ------------------------------------------------------------------ task 3
def judge_metrics(ref, jd):
    rr, rj = ref >= 2, jd >= 2
    sens = (rj & rr).sum() / rr.sum()
    spec = (~rj & ~rr).sum() / (~rr).sum()
    rec = [np.mean(jd[ref == g] == g) for g in range(K) if (ref == g).any()]
    return dict(ref_sens=sens, ref_spec=spec, bacc5=float(np.mean(rec)), n_ref_pos=int(rr.sum()),
                n_ref_neg=int((~rr).sum()))


def task3(c, e, out, rng, n_boot):
    t0 = C.now()
    n = len(c)
    idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    rows = []
    for direction, ref, jd in [('ref=C (consensus), judge=E (EyePACS)', c, e),
                               ('ref=E (EyePACS), judge=C (consensus)', e, c)]:
        pt = judge_metrics(ref, jd)
        bt = [judge_metrics(ref[i], jd[i]) for i in idx]
        for key, target in [('ref_sens', SENS_T), ('ref_spec', SPEC_T), ('bacc5', None)]:
            v = np.array([b[key] for b in bt])
            lo, hi = np.percentile(v, [2.5, 97.5])
            if target is None:
                cmp_ = ''
            elif lo > target:
                cmp_ = 'meets target (CI lower > target)'
            elif pt[key] > target:
                cmp_ = 'point above target, CI includes it'
            else:
                cmp_ = 'below target'
            rows.append([direction, key, pt[key], lo, hi, target if target is not None else '', cmp_,
                         pt['n_ref_pos'], pt['n_ref_neg']])
    C.write_csv(os.path.join(out, 'reader_as_judge.csv'),
                ['direction', 'metric', 'point', 'lo95', 'hi95', 'target', 'vs_target', 'n_ref_referable',
                 'n_ref_nonreferable'], rows)
    C.manifest(out, t0, dict(n_boot=n_boot, seed=[C.SEED, 3], n_images=int(n),
                             note='bAcc5 compared descriptively with the earlier perfect-reader ceiling 0.52-0.56'))


# ------------------------------------------------------------------ task 4
def task4(per_image_csv, deploy_csv, out):
    t0 = C.now()
    key = ('S2', 'resnet50', 'ce', 'lodo-RLDR', 'RLDR')
    per_image = [r for r in csv.DictReader(open(per_image_csv))
           if (r['setting'], r['backbone'], r['head'], r['source'], r['target']) == key]
    deploy = [r for r in csv.DictReader(open(deploy_csv))
           if (r['setting'], r['backbone'], r['head'], r['source'], r['target']) == key and r['axis'] == 'L']
    rows = []
    for m in ['M0', 'M2', 'M3', 'M4b', 'M5b']:
        for lab in (['none'] if m == 'M0' else ['k20', 'half']):
            row = [m, lab]
            for met in ['bacc', 'ref_sens', 'ref_spec']:
                lab15 = 'half' if m == 'M0' else lab  # M0 is label-free; per_image_lesion repeats it under every label
                r = [x for x in per_image if x['method'] == m and x['label'] == lab15 and x['metric'] == met]
                assert len(r) == 1, (m, lab, met, len(r))
                r = r[0]
                row += [float(r['point'])] + ([float(r['diff_vs_M0']), float(r['diff_lo95']), float(r['diff_hi95'])]
                                              if m != 'M0' else ['', '', ''])
            d = [x for x in deploy if x['judge'] == m and x['label'] == lab]
            assert len(d) == 1, (m, lab, len(d))
            row += [float(d[0]['D']), float(d[0]['D_lo']), float(d[0]['D_hi'])]
            rows.append(row)
    d = [x for x in deploy if x['judge'] == 'EyePACS']
    assert len(d) == 1
    rows.append(['EyePACS (reader)', 'none'] + [''] * 12 + [float(d[0]['D']), float(d[0]['D_lo']), float(d[0]['D_hi'])])
    hdr = ['method', 'label']
    for met in ['bacc5', 'ref_sens', 'ref_spec']:
        hdr += [f'{met}', f'{met}_diff_vs_M0', f'{met}_diff_lo95', f'{met}_diff_hi95']
    hdr += ['DEPLOY_D_axisL', 'DEPLOY_D_lo95', 'DEPLOY_D_hi95']
    C.write_csv(os.path.join(out, 'per_image_deploy_side_by_side.csv'), hdr, rows)
    C.manifest(out, t0, dict(inputs={per_image_csv: C.sha(per_image_csv), deploy_csv: C.sha(deploy_csv)},
                             note='per_image_lesion bootstrap seed 20260930 (eval-image variability only); read as saved'))


# ------------------------------------------------------------------ backbones ETA
RUNS = os.path.join(C.SSD, 'runs')
DRIVER = os.path.join(C.SSD, 'results', 'backbones', 'driver.log')


def _ts(day, hms):
    return dt.datetime.combine(day, dt.datetime.strptime(hms.split('.')[0], '%H:%M:%S').time())


def epoch_times(log):
    """(epoch, datetime) list from a main.py log (times only; dates rolled forward across midnight)."""
    out, day, prev = [], None, None
    start = None
    for l in open(log):
        m = re.match(r'\[(\d\d:\d\d:\d\d\.\d+)\] epoch: (\d+), total loss', l)
        if m:
            out.append((int(m.group(2)), m.group(1)))
    return out


def driver_events():
    ev = []
    for l in open(DRIVER):
        m = re.match(r'--- \[(\S+)\] (train begin|train end|outputs) .*?(\w{3} \w{3} +\d+ \d\d:\d\d:\d\d KST \d{4})', l)
        if m:
            ev.append((m.group(1), m.group(2), dt.datetime.strptime(m.group(3).replace('KST ', ''),
                                                                     '%a %b %d %H:%M:%S %Y')))
    return ev


def n_train(doms):
    return sum(sum(1 for l in open(os.path.join(C.GDR, 'splits', f'{d}_train.txt')) if l.strip()) for d in doms)


def eta():
    ev = driver_events()
    nowt = dt.datetime.now()
    D = C.DOMS
    # ViT: seconds per iteration-epoch from completed runs (train end - begin) / (100 * iters)
    vit = []
    for d in D:
        run = f'20260930_GDRNet_ce_vit_lodo-{d}'
        b = [t for r, k, t in ev if r == run and k == 'train begin']
        e = [t for r, k, t in ev if r == run and k == 'train end']
        o = [t for r, k, t in ev if r == run and k == 'outputs']
        it = math.ceil(n_train([x for x in D if x != d]) / 16)
        if b and e:
            vit.append(dict(run=run, iters=it, train_s=(e[-1] - b[-1]).total_seconds(),
                            out_s=(o[-1] - e[-1]).total_seconds() if o else None))
    vit_s_per_it = np.median([v['train_s'] / (100 * v['iters']) for v in vit])
    vit_out_s = np.median([v['out_s'] for v in vit if v['out_s']])
    # RETFound current run
    cur = sorted(glob.glob(os.path.join(RUNS, '20260930_GDRNet_ce_retfound_*')))
    cur = [c for c in cur if not os.path.exists(os.path.join(c, 'done'))]
    info = {}
    if cur:
        run = os.path.basename(cur[-1])
        ets = epoch_times(os.path.join(cur[-1], 'log.txt'))
        tgt = run.split('lodo-')[-1] if 'lodo-' in run else None
        it = math.ceil(n_train([x for x in D if x != tgt] if tgt else D) / 16)
        b = [t for r, k, t in ev if r == run and k == 'train begin'][-1]
        last_ep = ets[-1][0]
        last_t = _ts(b.date(), ets[-1][1])
        while last_t < b:
            last_t += dt.timedelta(days=1)
        # handle multi-day runs: approximate by elapsed from begin to now if log time < begin
        elapsed = (last_t - b).total_seconds()
        if elapsed < 0 or (nowt - last_t).total_seconds() > 3600 * 6:
            elapsed = (nowt - b).total_seconds()
        s_per_ep_all = elapsed / last_ep  # includes validation every 10 epochs
        # pure epoch time from the last 5 consecutive non-eval epochs
        tt = [_ts(b.date(), h) for _, h in ets[-6:]]
        gaps = [(y - x).total_seconds() % 86400 for x, y in zip(tt[:-1], tt[1:])]
        info = dict(current_run=run, last_epoch=last_ep, last_epoch_time=str(last_t), iters_per_epoch=it,
                    s_per_epoch_recent_median=float(np.median(gaps)), s_per_epoch_incl_eval=s_per_ep_all)
        ret_s_per_it = s_per_ep_all / it
        cur_end = last_t + dt.timedelta(seconds=(100 - last_ep) * s_per_ep_all)
    ratio = ret_s_per_it / vit_s_per_it
    ret_out_s = vit_out_s * ratio
    plan, t = [], cur_end + dt.timedelta(seconds=ret_out_s)
    plan.append(dict(run=info['current_run'], end_train=str(cur_end), end_outputs=str(t)))
    done_or_cur = {info['current_run']} | {r for r, k, _ in ev if k == 'train end'}
    remaining = [(f'20260930_GDRNet_ce_retfound_lodo-{d}', [x for x in D if x != d]) for d in D] + \
                [('20260930_GDRNet_ce_vit_all6', D), ('20260930_GDRNet_ce_retfound_all6', D)]
    for run, srcs in remaining:
        if run in done_or_cur:
            continue
        it = math.ceil(n_train(srcs) / 16)
        spi = ret_s_per_it if 'retfound' in run else vit_s_per_it
        dur = 100 * it * spi
        t = t + dt.timedelta(seconds=dur)
        te = t
        t = t + dt.timedelta(seconds=ret_out_s if 'retfound' in run else vit_out_s)
        plan.append(dict(run=run, iters_per_epoch=it, train_hours=dur / 3600, end_train=str(te), end_outputs=str(t)))
    # DDR stage 3: outputs on 6 GDRBench domains took vit_out_s for 11,357 images; DDR images from split files
    n_ddr = sum(sum(1 for l in open(f) if l.strip()) for f in glob.glob(os.path.join(C.GDR, 'splits', 'DDR_*.txt')))
    per_img_vit = vit_out_s / 11357
    n_models = dict(vit=7, retfound=7, resnet50=7 + 12, vit_single=12, retfound_single=12)
    ddr_s = n_ddr * per_img_vit * (7 + 12 + 7 * ratio + 12 * ratio + 19 * 0.5)
    t_ddr = t + dt.timedelta(seconds=ddr_s)
    plan.append(dict(run='stage3 DDR inference (57 models)', n_ddr_images=n_ddr, hours=ddr_s / 3600,
                     end=str(t_ddr), assumption='ViT per-image output time; RETFound x ratio; ResNet-50 x 0.5'))
    return dict(now=str(nowt), vit_s_per_iter=vit_s_per_it, retfound_s_per_iter=ret_s_per_it,
                retfound_over_vit=ratio, vit_output_s=vit_out_s, current=info, plan=plan,
                note='iterations per epoch = ceil(train images / 16) (matches the logged 384 for lodo-APTOS)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['task3', 'task4', 'eta', 'synthetic'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    C.check_env()
    C.check_prereg()
    if a.stage == 'task3':
        out = os.path.join(C.OUT, 'task3')
        C.lock(out, True)
        _, c, e = C.rldr_grades()
        task3(c, e, out, np.random.default_rng([C.SEED, 3]), C.N_BOOT)
    elif a.stage == 'task4':
        out = os.path.join(C.OUT, 'task4')
        C.lock(out, True)
        task4(PER_IMAGE_CI, DEPLOY_JOB, out)
    elif a.stage == 'eta':
        r = eta()
        p = os.path.join(C.OUT, 'eta_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '.json')
        json.dump(r, open(p, 'w'), indent=1, default=str)
        print(json.dumps(r, indent=1, default=str))
    else:
        assert a.out and not a.out.startswith(C.OUT)
        os.makedirs(a.out, exist_ok=True)
        rng = np.random.default_rng(3)
        c = rng.choice(K, 1593, p=[0.4, 0.1, 0.3, 0.1, 0.1])
        e = np.clip(c + rng.choice([-1, 0, 1], 1593), 0, 4)
        task3(c, e, a.out, rng, 200)
        # fake per_image_lesion / deploy_lesion csvs with the real column layout
        f15, f16 = os.path.join(a.out, 'fake15.csv'), os.path.join(a.out, 'fake16.csv')
        h15 = open(PER_IMAGE_CI).readline().strip().split(',')
        h16 = open(DEPLOY_JOB).readline().strip().split(',')
        with open(f15, 'w', newline='') as f:
            w = csv.DictWriter(f, h15)
            w.writeheader()
            for m in ['M0', 'M2', 'M3', 'M4b', 'M5b']:
                for lab in ['k20', 'half']:
                    for met in ['bacc', 'ref_sens', 'ref_spec']:
                        w.writerow(dict(setting='S2', backbone='resnet50', head='ce', source='lodo-RLDR', target='RLDR',
                                        method=m, label=lab, metric=met, point=rng.random(), lo95=0, hi95=1,
                                        diff_vs_M0='' if m == 'M0' else rng.random(), diff_lo95=0, diff_hi95=1))
        with open(f16, 'w', newline='') as f:
            w = csv.DictWriter(f, h16)
            w.writeheader()
            for m, lab in [('EyePACS', 'none'), ('M0', 'none')] + [(m, l) for m in ['M2', 'M3', 'M4b', 'M5b']
                                                                    for l in ['half', 'k20']]:
                w.writerow(dict(setting='S2', backbone='resnet50', head='ce', source='lodo-RLDR', target='RLDR',
                                axis='L', judge=m, label=lab, D=rng.random(), D_lo=0, D_hi=1))
        task4(f15, f16, a.out)
    print('done', C.now())


if __name__ == '__main__':
    main()
