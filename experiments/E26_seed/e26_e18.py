"""E26 task 3 (E18 tasks 1, 3, 5): run one E18_final stage for the seed-43/44 GDRNet ResNet-50 models with the
E26 output folder and model list. E18 scripts are imported unchanged; only e18_common's paths and the
pre-registration check are replaced (as E19 did).

  $E python experiments/E26_seed/e26_e18.py <seed> <module> <stage> [args]
  module: calib_run | task1_boot | distance | precheck
  $E = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E18_DIR = os.path.join(os.path.dirname(HERE), 'E18_final')
sys.path.insert(0, E18_DIR)
import e18_common as C  # noqa: E402

E26_PREREG = DR_OUT + '/analyses/E26/README_prereg_frozen.md'
E26_PREREG_SHA = '9420e28dbec7880d46dadd3f16803cabe2e045d211a092907621c66a664fd914'
CFG_SHA = {43: '4ac7ec97ad001872731342001ea4b4945e7aa0fa1850a0b1e0664741d1d50465',
           44: 'd629d279a1b8259c63b527533ce4347fe883dcbb03624ed7eb22fa8b913620eb'}
MODULES = ['calib_run', 'task1_boot', 'distance', 'precheck']


def main():
    seed = int(sys.argv[1])
    mod = sys.argv[2]
    assert mod in MODULES and seed in CFG_SHA
    e18_prereg, e18_sha = C.PREREG, C.PREREG_SHA
    cfg = os.path.join(HERE, f'config_e26_s{seed}.json')
    C.OUT = DR_OUT + f'/analyses/E26/e18_s{seed}'
    C.CFG_DEFAULT = cfg

    def check_prereg():
        assert C.sha(e18_prereg) == e18_sha, 'E18 pre-registration changed'
        assert C.sha(E26_PREREG) == E26_PREREG_SHA, 'E26 pre-registration changed'
        assert C.sha(cfg) == CFG_SHA[seed], 'E26 config changed'
    C.check_prereg = check_prereg
    sys.argv = [mod + '.py'] + sys.argv[3:]
    m = __import__(mod)
    assert m.C is C
    m.main()


if __name__ == '__main__':
    main()
