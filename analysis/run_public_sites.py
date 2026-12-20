"""public_sites: run one public_sites_v1 module with the public_sites output folder, pre-registration and model list (RETFound added).
The public_sites_v1 scripts are imported unchanged; only public_v1_common's paths and the pre-registration check are replaced.

  $E python analysis/run_public_sites.py <module> <stage> [args]
  module: rq1_recal_run | rq1_recal_boot | rq4_lesion_tracking | rq4_lesion_distance | rq1_precheck | robust_tidy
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

PUBLIC_V1_PREREG, PUBLIC_V1_PREREG_SHA = C.PREREG, C.PREREG_SHA
OUT = os.path.join(C.SSD, 'results', 'public_sites')
CFG = os.path.join(HERE, 'config_models.json')
CFG_SHA = '31f8f6101e95fcbf00c44e344d3c557b43be24266bdc0f5bc566f53957eff5eb'
TIDY = os.path.join(HERE, 'robust_tidy.py')
TIDY_SHA = '41d4a72c14895c9623a42125b9abb82f38e01d24b424f763960443f0bc99ee1a'

C.OUT = OUT
C.PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
C.PREREG_SHA = 'b18c760225b258e865ddb375c6ea2c768195d0f522ff785510467858e2648cdb'
C.CFG_DEFAULT = CFG


def check_prereg():
    assert C.sha(PUBLIC_V1_PREREG) == PUBLIC_V1_PREREG_SHA, 'public_sites_v1 pre-registration changed'
    assert C.sha(C.PREREG) == C.PREREG_SHA, 'public_sites pre-registration changed'
    assert C.sha(CFG) == CFG_SHA, 'public_sites config changed'
    assert C.sha(TIDY) == TIDY_SHA, 'robust_tidy.py changed'


C.check_prereg = check_prereg
MODULES = ['rq1_recal_run', 'rq1_recal_boot', 'rq4_lesion_tracking', 'rq4_lesion_distance', 'rq1_precheck', 'robust_tidy']


def main():
    mod = sys.argv[1]
    assert mod in MODULES, mod
    sys.argv = [mod + '.py'] + sys.argv[2:]
    m = __import__(mod)
    assert m.C is C
    if mod == 'rq1_recal_run' and 'synthetic' in sys.argv:   # random-data test also covers RETFound job names
        m.SYN_JOBS_CFG['models'][0]['backbones'].append('retfound')
    m.main()


if __name__ == '__main__':
    main()
