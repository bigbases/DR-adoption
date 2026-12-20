"""seeds task 2 (one GPU): per-image outputs of the seed 43/44 runs with backbones infer_outputs.py functions unchanged
(six GDRBench domains train+crossval, DDR) and the nmc NMC inference (stage-1 preprocessing). Only the run and
output folders are redirected: runs $DR_OUT/runs/seeds/s<seed>/<run>, outputs
$DR_OUT/results/seeds/outputs/s<seed>/<run>/<DOMAIN>.npz. Checks: backbones checks (epoch-100 confusion matrix),
stored expected vs probs (< 1e-4).

  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python training/infer_seeds.py
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = PROJ_ROOT
import infer_outputs as IO  # noqa: E402
import infer_nmc as INMC  # noqa: E402

SEEDS = (43, 44)
DATE = '20261013'
SIX = IO.SIX
RUN_IDS = [f'{DATE}_GDRNet_ce_resnet50_lodo-{t}' for t in SIX] + [f'{DATE}_GDRNet_ce_resnet50_all6']
OUT = DR_OUT + '/results/seeds/outputs'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') != '', 'set CUDA_VISIBLE_DEVICES to one GPU'
    meta = INMC.meta_table()
    nmc_paths = [INMC.C.prep_path(i) for i in meta['image_id']]
    man = []
    for seed in SEEDS:
        IO.RUNS = DR_OUT + f'/runs/seeds/s{seed}'
        IO.OUT = os.path.join(OUT, f's{seed}')
        for rid in RUN_IDS:
            t0 = time.time()
            rec = IO.run_model(rid, SIX + ['DDR'], None)
            head, net, clf, tra, bs, ck, wpaths, heads = INMC.load(rid)
            feats, logits = INMC.infer(net, clf, tra, bs, nmc_paths)
            p, e = IO.probs_expected(logits, head)
            out = os.path.join(IO.OUT, rid, 'NMC.npz')
            np.savez_compressed(out, images=np.array(nmc_paths), labels=meta['stage'], split=np.array(['nmc'] * len(nmc_paths)),
                                feats=feats, logits=logits, probs=p, expected=e, head=np.array(head), checkpoint=np.array(ck),
                                **heads, **meta)
            exd = {}
            for D in SIX + ['DDR', 'NMC']:
                z = np.load(os.path.join(IO.OUT, rid, f'{D}.npz'))
                exd[D] = float(np.abs((z['probs'].astype(np.float64) * np.arange(5)).sum(1) - z['expected']).max())
            assert max(exd.values()) < 1e-4, (rid, exd)
            rec.update(seed=seed, expected_maxdiff=exd, seconds=round(time.time() - t0, 1))
            man.append(rec)
            print(seed, rid, rec['checks'], max(exd.values()), flush=True)
            del net, clf
            IO.torch.cuda.empty_cache()
    json.dump(dict(time=time.strftime('%F %T'), runs=man, infer_outputs_sha256=IO.sha256(IO.__file__)),
              open(os.path.join(OUT, f'manifest_infer_{time.strftime("%Y%m%d_%H%M%S")}.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
