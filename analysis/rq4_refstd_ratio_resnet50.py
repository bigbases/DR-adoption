"""reference_standard_resnet50 task 2: reference_standard task 2 (label-effect ratio R) for model 30 only, S2 GDRNet ResNet-50 CE lodo-RLDR.

reference_standard left this model "not computable" because only its RLDR (held-out) outputs existed (multisource target_outputs).
reference_standard_resnet50 task 1 saved its six-domain outputs in the backbones format (results/backbones/outputs/<run>/), so the model is read
exactly like the ViT / RETFound lodo-RLDR models (spec kind 'backbones': source threshold on the crossval split of the
five training domains). Everything else is reference_standard code unchanged (boundary_shift.load_model / run_model / write /
summarise), the reference_standard pre-registration + amendment 1 (sha256 checked) and seed default_rng([20261001, 2, 30]).

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq4_refstd_ratio_resnet50.py run
  ... synthetic --out <scratch>   (random scores, results discarded)
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import rq4_refstd_ratio as BS  # noqa: E402

C = BS.C
RUN = '20260901_GDRNet_ce_resnet50_lodo-RLDR'


def spec30():
    s = BS.model_specs()[30]
    assert s['idx'] == 30 and s['run'] == RUN and s['kind'] == 'multisource', s
    return dict(s, kind='backbones')   # six-domain outputs now exist in results/backbones/outputs/<run>/


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    C.check_env()
    C.check_prereg()
    t0 = C.now()
    s = spec30()
    if a.stage == 'synthetic':
        assert a.out and not a.out.startswith(C.OUT)
        out = a.out
        os.makedirs(out, exist_ok=True)
        d = BS.synthetic_model(s, np.random.default_rng(7))
        d['tgt'] = {}   # real structure of a lodo-RLDR model: all non-RLDR domains are sources
    else:
        assert a.out is None
        out = os.path.join(C.OUT, 'task2', 'resnet50_s2')
        C.lock(out, True)
        d = BS.load_model(s)
    assert d['src'] is not None and not d['tgt'], 'expected: five-domain source, no other target (as ViT/RETFound)'
    res = BS.run_model((s, d, C.N_BOOT, [C.SEED, 2, s['idx']]))
    BS.write([res], out, C.N_BOOT)
    BS.summarise(out)
    C.manifest(out, t0, dict(n_boot=C.N_BOOT, seed=[C.SEED, 2, s['idx']], models=[RUN], kind='backbones (reference_standard_resnet50 task 1 outputs)',
                             backbones_outputs_dir=os.path.join(BS.BACKBONES_O, RUN)))
    print('done', C.now())


if __name__ == '__main__':
    main()
