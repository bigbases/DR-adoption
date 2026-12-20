"""Backbone swap for DGDR (GDRNet) without editing DGDR/.

DGDR's get_backbone() knows only ResNets and get_normalize() hardcodes the
ImageNet mean/std. This module replaces exactly those two functions, in place,
on the already-imported DGDR modules, so every other line of the GDRNet
training (DahLoss, FundusAug, SGD, MultiStepLR, epochs, seed, val/test passes,
last/ checkpoint) is DGDR's own code, unchanged.

Backbone-dependent values come from single_source (training/train_single_source*.py, 
train_ce_single_source.py: build_backbone, BACKBONE_CFG), not re-tuned:
  vit      timm 'vit_base_patch16_224' (augreg2_in21k_ft_in1k), num_classes=0,
           ImageNet mean/std
  retfound timm 'hf_hub:bitfount/RETFound_MAE', num_classes=0, mean/std 0.5
Both take 224x224 input, which DGDR's transforms already produce.
Learning rate / weight decay in single_source are 1e-3 / 5e-4 for every backbone, the
same values as DGDR's GDRBench.yaml, so the config is not touched.

Call apply(backbone) BEFORE the DGDR training/inference code builds anything.
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import os
import sys

PROJ = PROJ_ROOT
DGDR = os.path.join(REPO, 'DGDR')
if DGDR not in sys.path:
    sys.path.insert(0, DGDR)

import torch.nn as nn                       # noqa: E402
from torchvision import transforms          # noqa: E402

import dataset.data_manager as data_manager  # noqa: E402
import modeling.model_manager as model_manager  # noqa: E402

# single_source BACKBONE_CFG / build_backbone, copied verbatim
TIMM_NAME = {'vit': 'vit_base_patch16_224',
             'retfound': 'hf_hub:bitfount/RETFound_MAE'}
NORM = {'resnet50': ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        'vit': ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        'retfound': ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])}


class TimmBackbone(nn.Module):
    """timm model with num_classes=0 (pooled feature vector), plus the
    out_features() method DGDR's ERM/GDRNet call to size the classifier."""

    def __init__(self, name):
        super().__init__()
        import timm
        self.model = timm.create_model(TIMM_NAME[name], pretrained=True, num_classes=0)
        self._out_features = self.model.num_features

    def out_features(self):
        return self._out_features

    def forward(self, x):
        return self.model(x)


_orig_get_backbone = model_manager.get_backbone
_APPLIED = None


def apply(backbone):
    global _APPLIED
    assert backbone in NORM, backbone
    mean, std = NORM[backbone]

    def get_normalize():
        return transforms.Normalize(mean=mean, std=std)

    def get_backbone(cfg):
        if cfg.BACKBONE in TIMM_NAME:
            assert cfg.BACKBONE == backbone, (cfg.BACKBONE, backbone)
            return TimmBackbone(cfg.BACKBONE)
        return _orig_get_backbone(cfg)

    # both are looked up as module globals at call time by get_net() and the
    # get_*FundusAug / get_transform functions, so replacing them here is enough
    data_manager.get_normalize = get_normalize
    model_manager.get_backbone = get_backbone
    _APPLIED = backbone
    return {'backbone': backbone, 'timm': TIMM_NAME.get(backbone, 'DGDR resnet'),
            'norm_mean': mean, 'norm_std': std}
