"""Train GDRNet with a ViT-B/16 or RETFound backbone by running DGDR/main.py
unchanged after backbone_patch.apply().

Everything after `--backbone` is passed to DGDR/main.py as its own argv, so the
command line is the same as the ResNet-50 runs (E01 train_gdrnet_lodo.sh,
E09 train_multidomain.sh) with only --backbone and --output changed.

Usage (one GPU; see run_all.sh):
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python experiments/E14_backbone_ext/train_gdrnet_ext.py \
      vit --algorithm GDRNet --backbone vit ...main.py args...
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import backbone_patch  # noqa: E402

if __name__ == '__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') != '', 'set CUDA_VISIBLE_DEVICES to one GPU'
    bb = sys.argv[1]
    argv = sys.argv[2:]
    assert argv[argv.index('--backbone') + 1] == bb
    info = backbone_patch.apply(bb)
    print('E14 backbone patch:', info, flush=True)
    # main.py reads ./configs/datasets/GDRBench.yaml relative to cwd
    os.chdir(backbone_patch.DGDR)
    sys.argv = [os.path.join(backbone_patch.DGDR, 'main.py')] + argv
    runpy.run_path(sys.argv[0], run_name='__main__')
