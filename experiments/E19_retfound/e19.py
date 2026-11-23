"""E19: run one E18_final stage with the E19 output folder, pre-registration and model list (RETFound added).
The E18 scripts are imported unchanged; only e18_common's paths and the pre-registration check are replaced.

  $E python experiments/E19_retfound/e19.py <module> <stage> [args]
  module: calib_run | task1_boot | tracking | distance | precheck | robustness_tidy_e19
  $E = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E18_DIR = os.path.join(os.path.dirname(HERE), 'E18_final')
sys.path.insert(0, E18_DIR)
sys.path.insert(1, HERE)
import e18_common as C  # noqa: E402

E18_PREREG, E18_PREREG_SHA = C.PREREG, C.PREREG_SHA
OUT = os.path.join(C.SSD, 'analyses', 'E19')
CFG = os.path.join(HERE, 'config_e19_models.json')
CFG_SHA = '316b0918563f54df35c95770a0156fd28c88a4a18ad530422a46fb7cd0403fce'
TIDY = os.path.join(HERE, 'robustness_tidy_e19.py')
TIDY_SHA = 'e9c005dc650495c0714c33876854ae37950f2b033becd1c1cfb58fee006f5f6e'

C.OUT = OUT
C.PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
C.PREREG_SHA = 'b18c760225b258e865ddb375c6ea2c768195d0f522ff785510467858e2648cdb'
C.CFG_DEFAULT = CFG


def check_prereg():
    assert C.sha(E18_PREREG) == E18_PREREG_SHA, 'E18 pre-registration changed'
    assert C.sha(C.PREREG) == C.PREREG_SHA, 'E19 pre-registration changed'
    assert C.sha(CFG) == CFG_SHA, 'E19 config changed'
    assert C.sha(TIDY) == TIDY_SHA, 'robustness_tidy_e19.py changed'


C.check_prereg = check_prereg
MODULES = ['calib_run', 'task1_boot', 'tracking', 'distance', 'precheck', 'robustness_tidy_e19']


def main():
    mod = sys.argv[1]
    assert mod in MODULES, mod
    sys.argv = [mod + '.py'] + sys.argv[2:]
    m = __import__(mod)
    assert m.C is C
    if mod == 'calib_run' and 'synthetic' in sys.argv:   # random-data test also covers RETFound job names
        m.SYN_JOBS_CFG['models'][0]['backbones'].append('retfound')
    m.main()


if __name__ == '__main__':
    main()
