"""CORAL ordinal regression on a single domain.

Trains backbone + CoralLayer on ONE domain using FundusAug, then saves
the backbone weights and extracts features + CORAL logits for ALL 6 domains.

The thesis: if DR severity is a real axis, a model trained on domain A should
produce an ordinal ranking that transfers to domain B -- even though B's grade
boundaries may be shifted.  CORAL's K-1 cumulative thresholds make those
boundaries explicit and directly comparable across domains.

Usage:
  CUDA_VISIBLE_DEVICES=0 python training/train_single_source_ordinal.py --source APTOS
  CUDA_VISIBLE_DEVICES=0 python training/train_single_source_ordinal.py --source APTOS --backbone vit
  CUDA_VISIBLE_DEVICES=0 python training/train_single_source_ordinal.py --source APTOS --backbone retfound
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

PROJ = PROJ_ROOT
sys.path.insert(0, os.path.join(REPO, 'DGDR'))

from dataset.GDRBench import GDRBench
from dataset import fundusaug as FundusAug
from modeling.resnet import resnet50

ALL_DOMAINS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
DATA_ROOT = os.path.join(PROJ, 'datasets', 'GDRBench')
K = 5  # number of DR grades

BACKBONE_CFG = {
    'resnet50': {
        'norm_mean': [0.485, 0.456, 0.406],
        'norm_std': [0.229, 0.224, 0.225],
    },
    'vit': {
        'norm_mean': [0.485, 0.456, 0.406],
        'norm_std': [0.229, 0.224, 0.225],
    },
    'retfound': {
        'norm_mean': [0.5, 0.5, 0.5],
        'norm_std': [0.5, 0.5, 0.5],
    },
}


def build_backbone(name):
    if name == 'resnet50':
        net = resnet50(pretrained=True)
        return net, net.out_features()
    import timm
    if name == 'vit':
        net = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0)
        return net, net.num_features
    if name == 'retfound':
        net = timm.create_model('hf_hub:bitfount/RETFound_MAE', pretrained=True, num_classes=0)
        return net, net.num_features
    raise ValueError(f'Unknown backbone: {name}')


# ---------------------------------------------------------------------------
# CORAL head: shared weights, K-1 biases
# ---------------------------------------------------------------------------
class CoralHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.biases = nn.Parameter(torch.zeros(num_classes - 1))

    def forward(self, x):
        # (B, 1) + (K-1,) -> (B, K-1) cumulative logits
        return self.fc(x) + self.biases


# ---------------------------------------------------------------------------
# Transforms: reuse GDRNet's FundusAug pipeline
# ---------------------------------------------------------------------------
def get_train_transforms(backbone_name='resnet50'):
    """pre_FundusAug + post_FundusAug, matching GDRNet exactly."""
    cfg = BACKBONE_CFG[backbone_name]
    size = 256
    re_size = 224
    normalize = transforms.Normalize(mean=cfg['norm_mean'], std=cfg['norm_std'])
    tra_pre = transforms.Compose([
        transforms.Resize(size),
        transforms.ColorJitter(brightness=1.0, contrast=1.0,
                               saturation=1.0, hue=0.05),
        transforms.ToTensor(),
    ])
    post_aug1 = FundusAug.Compose([
        FundusAug.Sharpness(prob=0.5),
        FundusAug.Halo(size, prob=0.5),
        FundusAug.Hole(size, prob=0.5),
        FundusAug.Spot(size, prob=0.5),
        FundusAug.Blur(prob=0.5),
    ])
    post_aug2 = transforms.Compose([
        transforms.RandomCrop(re_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        normalize,
    ])
    tra_mask = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
    ])
    return tra_pre, {'post_aug1': post_aug1, 'post_aug2': post_aug2}, tra_mask


def get_test_transforms(backbone_name='resnet50'):
    cfg = BACKBONE_CFG[backbone_name]
    re_size = 224
    normalize = transforms.Normalize(mean=cfg['norm_mean'], std=cfg['norm_std'])
    tra_test = transforms.Compose([
        transforms.Resize((re_size, re_size)),
        transforms.ToTensor(),
        normalize,
    ])
    return tra_test


# ---------------------------------------------------------------------------
# FundusAug application (same as GDRNet.img_process)
# ---------------------------------------------------------------------------
def apply_fundus_aug(img_tensor, mask_tensor, fundus_aug):
    img_new, mask_new = fundus_aug['post_aug1'](
        img_tensor.clone(), mask_tensor.clone())
    img_new = img_new * mask_new
    img_new = fundus_aug['post_aug2'](img_new)
    return img_new


# ---------------------------------------------------------------------------
# CORAL loss (from coral_pytorch, inlined for clarity)
# ---------------------------------------------------------------------------
def coral_loss(logits, levels, reduction='mean'):
    """Binary CE on K-1 cumulative indicators."""
    loss = F.binary_cross_entropy_with_logits(logits, levels, reduction='none')
    loss = loss.sum(dim=1)
    if reduction == 'mean':
        return loss.mean()
    return loss


def labels_to_levels(labels, num_classes):
    """Convert integer labels to cumulative binary levels for CORAL."""
    levels = torch.zeros(len(labels), num_classes - 1, device=labels.device)
    for k in range(num_classes - 1):
        levels[:, k] = (labels > k).float()
    return levels


def levels_to_labels(logits):
    """Convert CORAL logits to predicted labels."""
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=1).long()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(source, backbone_name='resnet50', epochs=100, lr=1e-3, batch_size=16, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if backbone_name == 'resnet50':
        out_dir = os.path.join(DR_OUT, 'results', 'single_source', 'coral', f'source_{source}')
    else:
        out_dir = os.path.join(DR_OUT, 'results', 'single_source', 'coral', f'{backbone_name}_source_{source}')
    os.makedirs(out_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(out_dir, 'train.log')),
            logging.StreamHandler(),
        ],
        force=True)
    logging.info(f'CORAL training: source={source}, backbone={backbone_name}, epochs={epochs}, lr={lr}')

    # --- Data ---
    tra_pre, fundus_aug, tra_mask = get_train_transforms(backbone_name)
    tra_test = get_test_transforms(backbone_name)

    train_ds = GDRBench(root=DATA_ROOT, source_domains=[source],
                        target_domains=[], mode='train',
                        trans_basic=tra_pre, trans_mask=tra_mask)
    val_ds = GDRBench(root=DATA_ROOT, source_domains=[source],
                      target_domains=[], mode='val', trans_basic=tra_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4)

    logging.info(f'Train samples: {len(train_ds)}, Val samples: {len(val_ds)}')
    class_counts = np.bincount(np.array(train_ds.label), minlength=K)
    logging.info(f'Class distribution: {class_counts.tolist()}')

    # --- Model ---
    backbone, feat_dim = build_backbone(backbone_name)
    backbone = backbone.cuda()
    head = CoralHead(feat_dim, K).cuda()

    optimizer = torch.optim.SGD(
        [{'params': backbone.parameters()},
         {'params': head.parameters()}],
        lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # --- Train loop ---
    best_val_bacc = 0
    for epoch in range(1, epochs + 1):
        backbone.train()
        head.train()
        losses = []

        for image, mask, label, domain, _ in train_loader:
            image, mask, label = image.cuda(), mask.cuda(), label.cuda().long()
            img = apply_fundus_aug(image, mask, fundus_aug)

            features = backbone(img)
            logits = head(features)
            levels = labels_to_levels(label, K)
            loss = coral_loss(logits, levels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        scheduler.step()

        # --- Validation ---
        if epoch % 10 == 0 or epoch == epochs:
            backbone.eval()
            head.eval()
            all_labels, all_preds, all_probs = [], [], []
            with torch.no_grad():
                for image, label, domain, _ in val_loader:
                    image = image.cuda()
                    features = backbone(image)
                    logits = head(features)
                    preds = levels_to_labels(logits)
                    probs = torch.sigmoid(logits)

                    all_labels.append(label.numpy())
                    all_preds.append(preds.cpu().numpy())
                    all_probs.append(probs.cpu().numpy())

            labels = np.concatenate(all_labels)
            preds = np.concatenate(all_preds)
            probs = np.concatenate(all_probs)
            bacc = balanced_accuracy_score(labels, preds)

            logging.info(f'Epoch {epoch:3d}  loss={np.mean(losses):.4f}  '
                         f'val_bacc={bacc:.4f}  lr={scheduler.get_last_lr()[0]:.6f}')

            if bacc > best_val_bacc and epoch > epochs * 0.3:
                best_val_bacc = bacc
                torch.save(backbone.state_dict(),
                           os.path.join(out_dir, 'best_backbone.pth'))
                torch.save(head.state_dict(),
                           os.path.join(out_dir, 'best_head.pth'))

    # Save final model
    torch.save(backbone.state_dict(),
               os.path.join(out_dir, 'last_backbone.pth'))
    torch.save(head.state_dict(),
               os.path.join(out_dir, 'last_head.pth'))
    logging.info(f'Training done. Best val bacc: {best_val_bacc:.4f}')

    # --- Extract features + logits for ALL domains ---
    logging.info('Extracting features for all domains...')
    extract_all(backbone, head, out_dir, backbone_name)

    return out_dir


# ---------------------------------------------------------------------------
# Feature + logit extraction for all 6 domains
# ---------------------------------------------------------------------------
def extract_all(backbone, head, out_dir, backbone_name='resnet50'):
    backbone.eval()
    head.eval()
    tra_test = get_test_transforms(backbone_name)

    # Load all domains as "test" (uses train+crossval splits = all data)
    ds = GDRBench(root=DATA_ROOT, source_domains=[],
                  target_domains=ALL_DOMAINS, mode='test',
                  trans_basic=tra_test)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)

    feats, logits_list, labels, domains = [], [], [], []
    with torch.no_grad():
        for image, label, domain, _ in loader:
            image = image.cuda()
            f = backbone(image)
            lg = head(f)
            feats.append(f.cpu().numpy())
            logits_list.append(lg.cpu().numpy())
            labels.append(label.numpy())
            domains.append(domain.numpy())

    np.savez_compressed(
        os.path.join(out_dir, 'all_domains.npz'),
        feats=np.concatenate(feats).astype(np.float32),
        logits=np.concatenate(logits_list).astype(np.float32),
        labels=np.concatenate(labels),
        domains=np.concatenate(domains),
        domain_names=np.array(ALL_DOMAINS))
    logging.info(f'Saved all_domains.npz ({len(ds)} samples)')


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, choices=ALL_DOMAINS)
    ap.add_argument('--backbone', default='resnet50',
                    choices=['resnet50', 'vit', 'retfound'])
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    train(args.source, backbone_name=args.backbone, epochs=args.epochs,
          lr=args.lr, batch_size=args.batch_size, seed=args.seed)


if __name__ == '__main__':
    main()
