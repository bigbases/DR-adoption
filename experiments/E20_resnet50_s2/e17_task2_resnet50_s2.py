"""E20 task 2: E17 task 2 (label-effect ratio R) for model 30 only, S2 GDRNet ResNet-50 CE lodo-RLDR.

E17 left this model "not computable" because only its RLDR (held-out) outputs existed (E01 target_outputs).
E20 task 1 saved its six-domain outputs in the E14 format (analyses/E14/outputs/<run>/), so the model is read
exactly like the ViT / RETFound lodo-RLDR models (spec kind 'e14': source threshold on the crossval split of the
five training domains). Everything else is E17 code unchanged (boundary_shift.load_model / run_model / write /
summarise), the E17 pre-registration + amendment 1 (sha256 checked) and seed default_rng([20261001, 2, 30]).

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python experiments/E20_resnet50_s2/e17_task2_resnet50_s2.py run
  ... synthetic --out <scratch>   (random scores, results discarded)
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'E17_boundary_evidence'))
import boundary_shift as BS  # noqa: E402

C = BS.C
RUN = '20260901_GDRNet_ce_resnet50_lodo-RLDR'


def spec30():
    s = BS.model_specs()[30]
    assert s['idx'] == 30 and s['run'] == RUN and s['kind'] == 'e01', s
    return dict(s, kind='e14')   # six-domain outputs now exist in analyses/E14/outputs/<run>/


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
    C.manifest(out, t0, dict(n_boot=C.N_BOOT, seed=[C.SEED, 2, s['idx']], models=[RUN], kind='e14 (E20 task 1 outputs)',
                             e14_outputs_dir=os.path.join(BS.E14_O, RUN)))
    print('done', C.now())


if __name__ == '__main__':
    main()
