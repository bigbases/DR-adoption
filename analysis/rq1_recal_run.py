"""public_sites_v1 tasks 0-1 (fits): inputs / exclusions and the calibration benchmark rerun with per-image outputs.
CPU only, torch threads 1, no training or inference (only the recal_benchmark/per_image_lesion last-layer / bias refits).

Per job (model x target) the recal_benchmark protocol is applied unchanged (B.make_split, B.draw_shots, per_image_lesion fit_all,
B.label_free). GDRBench targets: 20 splits x 10 draws built on the ORIGINAL label array (as recal_benchmark), then the
pre-registered IDRiD exclusions are removed from calibration, shots and evaluation. DDR / DDRs: one split
(ddr_split.csv cal / eval), k-shot draws B.draw_shots(y, cal, k, 0, dom_idx, 0, draw) for draw 0..19,
half = all calibration images.

Saved per job (npz, indices over the post-exclusion image set): images (relative), y, score_E, probs_pre,
raw, s_coral, cal_mask / eval_mask (split, n), shots_k* (split, draw, 5k; -1 pad), pred_<LF> (split, n),
pred_<LAB> (split, label set, n) (-1 = not in the evaluation set), E_M5/E_M5b and P2_M5/P2_M5b
(split, label set, n; NaN outside evaluation), ins_pred_* and ins_E_* (in-sample: fit and evaluate on
all images of the target set).

Stages: run (writes task0/ and task1/per_image), check (per_image_lesion reproduction for overlapping jobs).
  E="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
  $E python analysis/rq1_recal_run.py run --procs 40
  $E python analysis/rq1_recal_run.py check --procs 40
  $E python analysis/rq1_recal_run.py synthetic --out <scratch>   # random data, discarded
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
import zlib
from multiprocessing import Pool

import numpy as np

import lib_public as C  # noqa: E402

B, R, FC = C.B, C.R, C.FC
K = C.K
G = dict(cfg=None, cfg_path=C.CFG_DEFAULT, out=C.OUT, synthetic=False)


def per_image_dir():
    return os.path.join(G['out'], 'task1', 'per_image')


def lsets_for(t):
    nd = C.N_DRAW_DDR if t in C.DDR_T else C.N_DRAW_GDR
    return [('half', 0)] + [(f'k{k}', dr) for k in C.KS for dr in range(nd)]


def run_job(jd, out_dir=None):
    import torch
    torch.set_num_threads(B.TORCH_THREADS)
    assert torch.get_num_threads() == B.TORCH_THREADS
    cfg = G['cfg']
    job = jd['job']
    d, chk = C.load(cfg, jd)
    d = R.prepare(d)
    y, E, keep = d['y'], d['E'], d['keep']
    code, di = C.set_code(job), C.dom_idx(cfg, job)
    ddr = job[4] in C.DDR_T
    n = int(keep.sum())
    new = np.full(len(y), -1)
    new[keep] = np.arange(n)
    LS = lsets_for(job[4])
    NL = len(LS)
    nd = C.N_DRAW_DDR if ddr else C.N_DRAW_GDR
    Rn = 1 if ddr else C.N_SPLIT
    head = d['head']
    S = dict(cal_mask=np.zeros((Rn, n), bool), eval_mask=np.zeros((Rn, n), bool))
    for k in C.KS:
        S[f'shots_k{k}'] = np.full((Rn, nd, K * k), -1, np.int32)
    for m in C.LF:
        S[f'pred_{m}'] = np.full((Rn, n), -1, np.int8)
    for m in C.LAB[head]:
        S[f'pred_{m}'] = np.full((Rn, NL, n), -1, np.int8)
    for m in C.PROB if head == 'ce' else []:
        S[f'E_{m}'] = np.full((Rn, NL, n), np.nan, np.float32)
        S[f'P2_{m}'] = np.full((Rn, NL, n), np.nan, np.float32)
    acc = {}
    excl_info = dict(n_draws_changed=0, n_draws_total=0, n_eval_removed=[], n_cal_removed=[])
    short = {k: 0 for k in C.KS}
    for rep in range(Rn):
        if ddr:
            cal0, ev0 = np.where(d['is_cal'])[0], np.where(~d['is_cal'])[0]
        else:
            cal0, ev0 = B.make_split(y, code, di, rep)      # original label array (recal_benchmark)
        cal, ev = cal0[keep[cal0]], ev0[keep[ev0]]
        excl_info['n_cal_removed'].append(int(len(cal0) - len(cal)))
        excl_info['n_eval_removed'].append(int(len(ev0) - len(ev)))
        S['cal_mask'][rep, new[cal]] = True
        S['eval_mask'][rep, new[ev]] = True
        yv = y[ev]
        lfp = B.label_free(d, E, ev, cal)
        for m, p in lfp.items():
            S[f'pred_{m}'][rep, new[ev]] = p
            for k2, v in B.metrics(yv, p).items():
                acc.setdefault((m, 'none'), {}).setdefault(k2, []).append(v)
        for li, (lab, dr) in enumerate(LS):
            if lab == 'half':
                item = cal
            else:
                k = int(lab[1:])
                item0, sh = B.draw_shots(y, cal0, k, code, di, 0 if ddr else rep, dr)
                short[k] += len(sh)
                item = item0[keep[item0]]
                excl_info['n_draws_total'] += 1
                excl_info['n_draws_changed'] += int(len(item) != len(item0))
                S[f'shots_{lab}'][rep, dr, :len(item)] = new[item]
            out, pr = R.fit_all(d, E, item, ev)
            for m, p in out.items():
                S[f'pred_{m}'][rep, li, new[ev]] = p
                for k2, v in B.metrics(yv, p).items():
                    acc.setdefault((m, lab), {}).setdefault(k2, []).append(v)
            for m, P in pr.items():
                S[f'E_{m}'][rep, li, new[ev]] = (P @ np.arange(K)).astype(np.float32)
                S[f'P2_{m}'][rep, li, new[ev]] = C.p2(P).astype(np.float32)
    allidx = np.where(keep)[0]
    ins, ipr = R.fit_all(d, E, allidx, allidx)
    ins = {**B.label_free(d, E, allidx, allidx), **ins}
    insm = {}
    for m, p in ins.items():
        S[f'ins_pred_{m}'] = p.astype(np.int8)
        insm[m] = B.metrics(y[allidx], p)
    for m, P in ipr.items():
        S[f'ins_E_{m}'] = (P @ np.arange(K)).astype(np.float32)
    res = {f'{m}|{lab}': {k: float(np.mean(v)) for k, v in r.items()} for (m, lab), r in acc.items()}
    meta = dict(job=list(job), run=d['run'], head=head, set=d['set'], set_code=code, dom_idx=di, n=n,
                n_before_exclusion=int(len(y)), n_split=Rn, n_draw=nd, lsets=[f'{a}:{b}' for a, b in LS],
                methods_labelfree=C.LF, methods_labelled=C.LAB[head], seed=B.SEED, ddr=ddr)
    od = out_dir or per_image_dir()
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, C.jkey(job) + '.npz')
    extra = {'s_coral': d['s'][keep].astype(np.float32)} if head == 'coral' else {}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), images=d['rel'][keep], y=y[keep].astype(np.int8),
                        score_E=E[keep].astype(np.float32), probs_pre=d['probs_pre'][keep].astype(np.float32),
                        raw=d['raw'][keep].astype(np.int8), **extra, **S)
    return dict(job=list(job), meta=meta, res=res, insample=insm, short=short, npz=path, checks=chk,
                excl=dict(n_draws_changed=excl_info['n_draws_changed'], n_draws_total=excl_info['n_draws_total'],
                          n_cal_removed_mean=float(np.mean(excl_info['n_cal_removed'])),
                          n_eval_removed_mean=float(np.mean(excl_info['n_eval_removed']))))


def _init(cfg, out, synthetic):
    G.update(cfg=cfg, out=out, synthetic=synthetic)
    if synthetic:
        C.G['synthetic_loader'] = synthetic_loader


def _size(jd):
    t = jd['job'][4]
    if t in C.DDR_T:
        return 10 ** 6
    return len(C.split_rel(t)[0]) if not G['synthetic'] else 1


def stage_run(procs):
    t0 = C.now()
    for f in ('task0', 'task1'):
        C.take_lock(os.path.join(G['out'], f), synthetic=G['synthetic'])
    jobs = C.expand(G['cfg'])
    order = sorted(range(len(jobs)), key=lambda i: -_size(jobs[i]))
    with Pool(procs, initializer=_init, initargs=(G['cfg'], G['out'], G['synthetic'])) as pool:
        res = list(pool.imap(run_job, [jobs[i] for i in order], chunksize=1))
    res = [r for _, r in sorted(zip(order, res))]
    json.dump(res, open(os.path.join(G['out'], 'task1', 'per_target.json'), 'w'), indent=0)
    # task 0 tables
    inp, exc = [], []
    for r in res:
        jb = dict(zip(C.JOBF, r['job']))
        inp.append({**jb, **r['checks'], 'set': r['meta']['set'], 'set_code': r['meta']['set_code'],
                    'dom_idx': r['meta']['dom_idx'],
                    'file_sha256': C.sha(r['checks']['file']) if not G['synthetic'] else ''})
        exc.append({**jb, 'n_before': r['meta']['n_before_exclusion'], 'n_after': r['meta']['n'],
                    **r['excl'], **{f'short_k{k}': v for k, v in r['short'].items()}})
    C.write_csv(os.path.join(G['out'], 'task0', 'inputs_per_job.csv'), inp)
    C.write_csv(os.path.join(G['out'], 'task0', 'exclusions_per_job.csv'), exc)
    tg = {}
    for r in res:
        t = r['job'][4]
        key = (t, r['meta']['set'])
        tg.setdefault(key, set()).add((r['meta']['n_before_exclusion'], r['meta']['n']))
    trows = []
    for (t, s), v in sorted(tg.items()):
        assert len(v) == 1, (t, s, v)
        a, b = v.pop()
        trows.append(dict(target=t, set=s, n_before=a, n_after=b, n_removed=a - b))
    if not G['synthetic']:
        rows = C.read_csv(C.DDR_SPLIT)
        for u in ('main', 'sensitivity_only', 'excluded'):
            rr = [x for x in rows if x['use'] == u]
            trows.append(dict(target='DDR rows', set=u, n_before=len(rr),
                              n_after=sum(x['ddr_split'] == 'cal' for x in rr),
                              n_removed=sum(x['ddr_split'] == 'eval' for x in rr),
                              note='n_after = cal, n_removed = eval' if u != 'excluded' else
                              ';'.join(sorted({x['exclusion'] for x in rr}))))
    C.write_csv(os.path.join(G['out'], 'task0', 'target_counts.csv'), trows)
    # determinism: one job again in a fresh process
    det = next((j for j in jobs if tuple(j['job']) == B.DET_JOB), jobs[0])
    scratch = os.path.join(G['out'], 'task1', '_det_rerun')
    with Pool(1, initializer=_init, initargs=(G['cfg'], G['out'], G['synthetic'])) as pool:
        again = pool.starmap(run_job, [(det, scratch)])[0]
    first = next(r for r in res if r['job'] == list(det['job']))
    a, b = np.load(first['npz']), np.load(again['npz'])
    same = set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == 'f')
                                                 for k in a.files)
    os.remove(again['npz'])
    os.rmdir(scratch)
    me = os.path.abspath(__file__)
    json.dump(dict(script_sha256=C.sha(me), common_sha256=C.sha(C.__file__), config=G['cfg_path'],
                   config_sha256=C.sha(G['cfg_path']), prereg_sha256=C.PREREG_SHA, n_jobs=len(res),
                   determinism_job='|'.join(det['job']), determinism_identical=bool(same),
                   torch_threads=B.TORCH_THREADS, start=t0, end=C.now()),
              open(os.path.join(G['out'], 'task1', 'manifest_run.json'), 'w'), indent=1)
    assert same, 'rerun in a fresh process differs'
    print('run done', len(res))


# ------------------------------------------------------------------ per_image_lesion reproduction
def check_job(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    p15 = os.path.join(C.per_image_lesion, 'task1', 'per_image', C.jkey(meta['job']) + '.npz')
    if meta['ddr'] or not os.path.exists(p15):
        return None
    e = np.load(p15)
    m15 = json.loads(str(e['meta']))
    r = dict(zip(C.JOBF, meta['job']))
    r['idrid_target'] = meta['job'][4] == 'IDRID'
    if r['idrid_target']:
        r['note'] = 'not compared because of excluded images (prespecified)'
        return r
    assert m15['lsets'] == meta['lsets']
    n_mis, n_tot, emax = 0, 0, 0.0
    for rep in range(meta['n_split']):
        evm = z['eval_mask'][rep]
        assert np.array_equal(np.where(evm)[0], e['idx_eval'][rep])
        assert np.array_equal(np.where(z['cal_mask'][rep])[0], e['idx_cal'][rep])
        for m in meta['methods_labelfree']:
            a = z[f'pred_{m}'][rep][evm]
            n_mis += int((a != e[f'pred_{m}'][rep]).sum())
            n_tot += len(a)
        for m in meta['methods_labelled']:
            a = z[f'pred_{m}'][rep][:, evm]
            n_mis += int((a != e[f'pred_{m}'][rep]).sum())
            n_tot += a.size
        for m in (C.PROB if meta['head'] == 'ce' else []):
            a = z[f'E_{m}'][rep][:, evm]
            emax = max(emax, float(np.abs(a - e[f'E_{m}'][rep]).max()))
        for k in C.KS:
            assert np.array_equal(z[f'shots_k{k}'][rep], e[f'shots_k{k}'][rep])
    r.update(n_pred=n_tot, n_pred_mismatch=n_mis, max_abs_E_post_diff=emax, identical=n_mis == 0 and emax == 0)
    return r


def stage_check(procs):
    folder = os.path.join(G['out'], 'task1')
    C.take_lock(folder, 'check_ran.json', synthetic=G['synthetic'])
    res = json.load(open(os.path.join(folder, 'per_target.json')))
    with Pool(procs) as pool:
        rows = [r for r in pool.map(check_job, [r['npz'] for r in res]) if r]
    C.write_csv(os.path.join(folder, 'reproduce_per_image.csv'), rows)
    cmp_ = [r for r in rows if not r['idrid_target']]
    s = dict(n_jobs_compared=len(cmp_), n_identical=sum(r['identical'] for r in cmp_),
             n_mismatch_total=int(sum(r['n_pred_mismatch'] for r in cmp_)),
             max_abs_E_post_diff=max([r['max_abs_E_post_diff'] for r in cmp_], default=0.0), end=C.now())
    json.dump(s, open(os.path.join(folder, 'reproduce_per_image_summary.json'), 'w'), indent=1)
    print('per_image_lesion reproduction', s)


# ------------------------------------------------------------------ synthetic data (tests only)
SYN_JOBS_CFG = dict(
    domains=B.DOMS + list(C.DDR_T), gdr_targets=['APTOS', 'IDRID'], backbones='',
    models=[{'setting': 'S1', 'loader': 'single_source', 'backbones': ['resnet50', 'vit'], 'heads': ['ce', 'coral'],
             'sources': ['APTOS', 'IDRID'], 'targets': 'all_but_source', 'ddr': True, 'run': {}, 'head_ckpt': {}},
            {'setting': 'S2', 'loader': 'target_outputs_npz', 'backbone': 'resnet50', 'head': 'ce', 'ddr': True,
             'targets': ['RLDR'], 'source': 'lodo-{t}', 'run': 'x', 'path': ''},
            {'setting': 'S3', 'loader': 'all6_crossval_npz', 'backbone': 'resnet50', 'head': 'ce', 'ddr': True,
             'targets': ['IDRID', 'RLDR'], 'source': 'all6', 'run': 'x', 'path': ''}])


def synthetic_loader(cfg, jd):
    s, bb, hd, src, t = jd['job']
    rng = np.random.default_rng(zlib.crc32(C.jkey(jd['job']).encode()))
    big = t in C.DDR_T
    cnt = [300, 120, 200, 60, 50] if big else [60, 40, 70, 30, 20]
    y = np.repeat(np.arange(K), cnt)
    trng = np.random.default_rng(zlib.crc32(t.encode()))     # same images / labels for every model on t
    y = y[trng.permutation(len(y))]
    n, f = len(y), 16
    X = (rng.normal(size=(n, f)) + y[:, None] * 0.3).astype(np.float32)
    rel = np.array([f'{t}/img_{i}.jpg' for i in range(n)])
    keep = np.ones(n, bool)
    if t == 'IDRID':
        keep[trng.choice(n, 6 if s != 'S3' else 1, replace=False)] = False
    d = dict(y=y, X=X, rel=rel, keep=keep, run='synthetic', set='crossval' if (s == 'S3' and not big) else 'full')
    if big:
        d['is_cal'] = trng.random(n) < 0.7
    if hd == 'coral':
        w = rng.normal(size=f) * 0.3
        b = np.array([0.5, 0.0, -0.5, -1.0])
        d.update(logits=((X.astype(np.float64) @ w)[:, None] + b).astype(np.float32), head='coral', w=w, b=b)
    else:
        W = (rng.normal(size=(K, f)) * 0.3).astype(np.float32)
        b = np.zeros(K, np.float32)
        d.update(logits=(X @ W.T + b).astype(np.float32), head='ce', W=W, b=b)
    return d, dict(run='synthetic', file='')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'check', 'synthetic'])
    ap.add_argument('--config', default=C.CFG_DEFAULT)
    ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    C.check_prereg()
    C.check_inputs()
    if a.stage == 'synthetic':
        assert not a.out.startswith(C.SSD), 'synthetic runs go to a scratch folder'
        _init(SYN_JOBS_CFG, a.out, True)
        G['cfg_path'] = os.path.join(a.out, 'synthetic_config.json')
        os.makedirs(a.out, exist_ok=True)
        json.dump(SYN_JOBS_CFG, open(G['cfg_path'], 'w'))
        stage_run(a.procs)
        return
    assert a.out == C.OUT
    G['cfg_path'] = a.config
    _init(C.load_config(a.config), a.out, False)
    dict(run=stage_run, check=stage_check)[a.stage](a.procs)


if __name__ == '__main__':
    main()
