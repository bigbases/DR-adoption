"""seeds: train one GDRNet ResNet-50 run with a different seed by running DGDR/main.py unchanged after setting
configs.defaults._C.SEED (DGDR has no seed argument; setup_cfg clones these defaults, and the domain-balanced
batch sampler and setup_seed both read cfg.SEED). Everything after the seed is passed to main.py as its own argv,
identical to the original ResNet-50 runs except --output.

  CUDA_VISIBLE_DEVICES=0 python training/train_gdrnet_seed.py <seed> --root ... --algorithm GDRNet ...
  python training/train_gdrnet_seed.py <seed> --dry-run ...   (print cfg.SEED from setup_cfg, no training)
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import os
import runpy
import sys

PROJ = PROJ_ROOT
DGDR = os.path.join(REPO, 'DGDR')

if __name__ == '__main__':
    seed = int(sys.argv[1])
    argv = sys.argv[2:]
    dry = '--dry-run' in argv
    argv = [a for a in argv if a != '--dry-run']
    sys.path.insert(0, DGDR)
    os.chdir(DGDR)
    import configs.defaults as D
    D._C.SEED = seed
    if dry:
        sys.argv = ['main.py'] + argv
        from utils.args import get_args, setup_cfg
        cfg = setup_cfg(get_args())
        print('cfg.SEED =', cfg.SEED, '| output =', cfg.OUTPUT_PATH)
        sys.exit(0)
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') != '', 'set CUDA_VISIBLE_DEVICES to one GPU'
    print('seeds seed patch: cfg.SEED =', seed, flush=True)
    sys.argv = [os.path.join(DGDR, 'main.py')] + argv
    runpy.run_path(sys.argv[0], run_name='__main__')
