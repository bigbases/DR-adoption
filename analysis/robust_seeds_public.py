"""seeds task 3 (public_sites_v1 tasks 1, 3, 5): run one public_sites_v1 module for the seed-43/44 GDRNet ResNet-50 models with the
seeds output folder and model list. public_sites_v1 scripts are imported unchanged; only public_v1_common's paths and the
pre-registration check are replaced (as public_sites did).

  $E python analysis/robust_seeds_public.py <seed> <module> <stage> [args]
  module: rq1_recal_run | rq1_recal_boot | rq4_lesion_distance | rq1_precheck
  $E = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import lib_public as C  # noqa: E402

SEEDS_PREREG = DR_OUT + '/results/seeds/README_prereg_frozen.md'
SEEDS_PREREG_SHA = '9420e28dbec7880d46dadd3f16803cabe2e045d211a092907621c66a664fd914'
CFG_SHA = {43: '2856d89015933821071e4dc2332dff2c3423066c155b1532da0d9922954450aa',
           44: 'a5af10d4e7a2560d19a522b41e689dafe02c87a6c905e39b68feb20167ec0d20'}
MODULES = ['rq1_recal_run', 'rq1_recal_boot', 'rq4_lesion_distance', 'rq1_precheck']


def main():
    seed = int(sys.argv[1])
    mod = sys.argv[2]
    assert mod in MODULES and seed in CFG_SHA
    public_v1_prereg, public_v1_sha = C.PREREG, C.PREREG_SHA
    cfg = os.path.join(HERE, f'config_models_seed{seed}.json')
    C.OUT = DR_OUT + f'/results/seeds/public_v1_s{seed}'
    C.CFG_DEFAULT = cfg

    def check_prereg():
        assert C.sha(public_v1_prereg) == public_v1_sha, 'public_sites_v1 pre-registration changed'
        assert C.sha(SEEDS_PREREG) == SEEDS_PREREG_SHA, 'seeds pre-registration changed'
        assert C.sha(cfg) == CFG_SHA[seed], 'seeds config changed'
    C.check_prereg = check_prereg
    sys.argv = [mod + '.py'] + sys.argv[3:]
    m = __import__(mod)
    assert m.C is C
    m.main()


if __name__ == '__main__':
    main()
