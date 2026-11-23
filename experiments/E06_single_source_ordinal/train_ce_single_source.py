"""Cross-Entropy baseline on a single domain.

Identical to train_coral_single.py except:
  - CoralHead → nn.Linear(feat_dim, K)
  - coral_loss → F.cross_entropy
  - levels_to_labels → argmax

Everything else (backbone, optimizer, augmentation, scheduler, model selection)
is kept identical so the comparison isolates the loss function.

Usage:
  CUDA_VISIBLE_DEVICES=0 python experiments/E06_single_source_ordinal/train_ce_single_source.py --source APTOS
  CUDA_VISIBLE_DEVICES=0 python experiments/E06_single_source_ordinal/train_ce_single_source.py --source APTOS --backbone vit
  CUDA_VISIBLE_DEVICES=0 python experiments/E06_single_source_ordinal/train_ce_single_source.py --source APTOS --backbone retfound
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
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

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ, 'DGDR'))

from dataset.GDRBench import GDRBench
from dataset import fundusaug as FundusAug
from modeling.resnet import resnet50

ALL_DOMAINS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
DATA_ROOT = os.path.join(PROJ, 'datasets', 'GDRBench')
K = 5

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


def get_train_transforms(backbone_name='resnet50'):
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


def apply_fundus_aug(img_tensor, mask_tensor, fundus_aug):
    img_new, mask_new = fundus_aug['post_aug1'](
        img_tensor.clone(), mask_tensor.clone())
    img_new = img_new * mask_new
    img_new = fundus_aug['post_aug2'](img_new)
    return img_new


def train(source, backbone_name='resnet50', epochs=100, lr=1e-3, batch_size=16,
          seed=0, save_ckpt=False):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if backbone_name == 'resnet50':
        out_dir = os.path.join(PROJ, 'results', 'ce', f'source_{source}')
    else:
        out_dir = os.path.join(PROJ, 'results', 'ce', f'{backbone_name}_source_{source}')
    os.makedirs(out_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(out_dir, 'train.log')),
            logging.StreamHandler(),
        ],
        force=True)
    logging.info(f'CE training: source={source}, backbone={backbone_name}, epochs={epochs}, lr={lr}')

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

    backbone, feat_dim = build_backbone(backbone_name)
    backbone = backbone.cuda()
    head = nn.Linear(feat_dim, K).cuda()

    optimizer = torch.optim.SGD(
        [{'params': backbone.parameters()},
         {'params': head.parameters()}],
        lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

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
            loss = F.cross_entropy(logits, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        scheduler.step()

        if epoch % 10 == 0 or epoch == epochs:
            backbone.eval()
            head.eval()
            all_labels, all_preds = [], []
            with torch.no_grad():
                for image, label, domain, _ in val_loader:
                    image = image.cuda()
                    features = backbone(image)
                    logits = head(features)
                    preds = logits.argmax(dim=1)
                    all_labels.append(label.numpy())
                    all_preds.append(preds.cpu().numpy())

            labels = np.concatenate(all_labels)
            preds = np.concatenate(all_preds)
            bacc = balanced_accuracy_score(labels, preds)

            logging.info(f'Epoch {epoch:3d}  loss={np.mean(losses):.4f}  '
                         f'val_bacc={bacc:.4f}  lr={scheduler.get_last_lr()[0]:.6f}')

            if bacc > best_val_bacc and epoch > epochs * 0.3:
                best_val_bacc = bacc
                torch.save(backbone.state_dict(),
                           os.path.join(out_dir, 'best_backbone.pth'))
                torch.save(head.state_dict(),
                           os.path.join(out_dir, 'best_head.pth'))

    torch.save(backbone.state_dict(),
               os.path.join(out_dir, 'last_backbone.pth'))
    torch.save(head.state_dict(),
               os.path.join(out_dir, 'last_head.pth'))
    logging.info(f'Training done. Best val bacc: {best_val_bacc:.4f}')

    if save_ckpt:
        import shutil
        ckpt_dir = DR_OUT + f'/checkpoints/ce_{backbone_name}_source_{source}'
        os.makedirs(ckpt_dir, exist_ok=True)
        for fn in ['best_backbone.pth', 'best_head.pth']:
            src = os.path.join(out_dir, fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(ckpt_dir, fn))
        logging.info(f'Checkpoints copied to {ckpt_dir}')

    # Load best model for extraction
    backbone.load_state_dict(torch.load(os.path.join(out_dir, 'best_backbone.pth')))
    head.load_state_dict(torch.load(os.path.join(out_dir, 'best_head.pth')))

    logging.info('Extracting features for all domains...')
    extract_all(backbone, head, out_dir, backbone_name)

    return out_dir


def extract_all(backbone, head, out_dir, backbone_name='resnet50'):
    backbone.eval()
    head.eval()
    tra_test = get_test_transforms(backbone_name)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, choices=ALL_DOMAINS)
    ap.add_argument('--backbone', default='resnet50',
                    choices=['resnet50', 'vit', 'retfound'])
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()

    train(args.source, backbone_name=args.backbone, epochs=args.epochs,
          lr=args.lr, batch_size=args.batch_size, seed=args.seed,
          save_ckpt=args.save_ckpt)


if __name__ == '__main__':
    main()
