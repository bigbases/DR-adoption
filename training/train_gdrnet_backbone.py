"""Train GDRNet with a ViT-B/16 or RETFound backbone by running DGDR/main.py
unchanged after backbone_patch.apply().

Everything after `--backbone` is passed to DGDR/main.py as its own argv, so the
command line is the same as the ResNet-50 runs (multisource train_gdrnet_lodo.sh,
pooled train_multidomain.sh) with only --backbone and --output changed.

Usage (one GPU; see run_all.sh):
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python training/train_gdrnet_backbone.py \
      vit --algorithm GDRNet --backbone vit ...main.py args...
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

HERE = os.path.dirname(os.path.abspath(__file__))
import backbone_patch  # noqa: E402

if __name__ == '__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') != '', 'set CUDA_VISIBLE_DEVICES to one GPU'
    bb = sys.argv[1]
    argv = sys.argv[2:]
    assert argv[argv.index('--backbone') + 1] == bb
    info = backbone_patch.apply(bb)
    print('backbones backbone patch:', info, flush=True)
    # main.py reads ./configs/datasets/GDRBench.yaml relative to cwd
    os.chdir(backbone_patch.DGDR)
    sys.argv = [os.path.join(backbone_patch.DGDR, 'main.py')] + argv
    runpy.run_path(sys.argv[0], run_name='__main__')
