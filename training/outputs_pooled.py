"""Train/crossval outputs of the 6-domain GDRNet at its last (epoch-100) weights.

Input for analyze_per_domain_boundary.py. The run's root best_model.pth is the
epoch-70 checkpoint picked on the pooled crossval, so the analysis uses `last/`
(saved by DGDR/main.py after the loop) instead.

Loader and transform follow the training-time test pass:
GDRBench(mode='test', target_domains=[d]) reads {d}_train then {d}_crossval,
with get_pre_FundusAug's tra_test. Two checks against log.txt, both exact:
  - argmax over the 6 crossval splits pooled == 'val - epoch: 100' confusion
  - argmax over APTOS train+crossval      == 'test - epoch: 100' confusion
(train_multidomain.sh used APTOS as the dummy target).

Usage (one GPU):
  CUDA_VISIBLE_DEVICES=0 python training/outputs_pooled.py
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJ = PROJ_ROOT
sys.path.insert(0, os.path.join(REPO, 'DGDR'))

from configs.defaults import _C as cfg_default          # noqa: E402
from dataset.GDRBench import GDRBench                   # noqa: E402
from dataset.data_manager import get_pre_FundusAug      # noqa: E402
import modeling.model_manager as models                 # noqa: E402

ALL_DOMAINS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
DATA_ROOT = os.path.join(PROJ, 'datasets', 'GDRBench')
RUN_DIR = DR_OUT + '/runs/20260909_GDRNet_ce_resnet50_all6'
OUT_DIR = DR_OUT + '/results/outputs_pooled/per_domain_boundary/outputs'
BATCH = 16   # cfg.BATCH_SIZE; see multisource prep_gdrnet_lodo_target_outputs.py on batch 64


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_cfg():
    cfg = cfg_default.clone()
    cfg.merge_from_file(os.path.join(REPO, 'DGDR', 'configs', 'datasets', 'GDRBench.yaml'))
    cfg.ALGORITHM = 'GDRNet'
    cfg.BACKBONE = 'resnet50'
    cfg.DATASET.ROOT = DATA_ROOT
    cfg.DATASET.NUM_CLASSES = 5
    cfg.DATASET.SOURCE_DOMAINS = list(ALL_DOMAINS)
    cfg.DATASET.TARGET_DOMAINS = ['APTOS']
    cfg.freeze()
    return cfg


def log_confusion(tag):
    """5x5 confusion printed after '<tag> - epoch: 100' in log.txt."""
    lines = open(os.path.join(RUN_DIR, 'log.txt')).read().splitlines()
    i = next(i for i, l in enumerate(lines) if f'{tag} - epoch: 100,' in l)
    j = next(j for j in range(i, len(lines)) if 'confusion matrix' in lines[j])
    rows = [list(map(int, re.findall(r'\d+', lines[j + 1 + r]))) for r in range(5)]
    return np.array(rows)


def confusion(y, p):
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, p), 1)
    return cm


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') != '', 'one GPU'
    t0 = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    cfg = build_cfg()
    net_path = os.path.join(RUN_DIR, 'last', 'best_model.pth')
    clf_path = os.path.join(RUN_DIR, 'last', 'best_classifier.pth')
    net = models.get_net(cfg)
    clf = models.get_classifier(net.out_features(), cfg)
    net.load_state_dict(torch.load(net_path, map_location='cpu'))
    clf.load_state_dict(torch.load(clf_path, map_location='cpu'))
    net, clf = net.cuda().eval(), clf.cuda().eval()
    _, tra_test, _ = get_pre_FundusAug(cfg)

    out = {}
    for d in ALL_DOMAINS:
        ds = GDRBench(root=DATA_ROOT, source_domains=[d], target_domains=[d],
                      mode='test', trans_basic=tra_test)
        n_tr = sum(1 for l in open(os.path.join(DATA_ROOT, 'splits', f'{d}_train.txt')) if l.strip())
        loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=4)
        feats, logits, labels = [], [], []
        with torch.no_grad():
            for image, label, _, _ in loader:
                f = net(image.cuda())
                feats.append(f.cpu().numpy().astype(np.float32))
                logits.append(clf(f).cpu().numpy().astype(np.float32))
                labels.append(label.numpy())
        feats, logits, labels = map(np.concatenate, (feats, logits, labels))
        images = np.array([str(p) for p in ds.data])
        for split, sl in (('train', slice(0, n_tr)), ('crossval', slice(n_tr, None))):
            out[f'{d}/{split}/feats'] = feats[sl]
            out[f'{d}/{split}/logits'] = logits[sl]
            out[f'{d}/{split}/labels'] = labels[sl].astype(np.int64)
            out[f'{d}/{split}/images'] = images[sl]
        print(f'{d}: train {n_tr}, crossval {len(labels) - n_tr}', flush=True)

    cm_val = sum(confusion(out[f'{d}/crossval/labels'], out[f'{d}/crossval/logits'].argmax(1))
                 for d in ALL_DOMAINS)
    cm_test = confusion(np.concatenate([out[f'APTOS/{s}/labels'] for s in ('train', 'crossval')]),
                        np.concatenate([out[f'APTOS/{s}/logits'] for s in ('train', 'crossval')]).argmax(1))
    checks = {'val_epoch100': bool((cm_val == log_confusion('val')).all()),
              'test_epoch100': bool((cm_test == log_confusion('test')).all())}
    print('log checks:', checks, flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    npz = os.path.join(OUT_DIR, 'last_outputs.npz')
    np.savez_compressed(npz, W=clf.weight.detach().cpu().numpy(),
                        b=clf.bias.detach().cpu().numpy(), **out)
    with open(os.path.join(OUT_DIR, 'prep_manifest.json'), 'w') as f:
        json.dump({'script': os.path.relpath(__file__, REPO), 'script_sha256': sha256(__file__),
                   'gpu': 'CUDA_VISIBLE_DEVICES=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''), 'batch': BATCH, 'start': t0,
                   'finish': time.strftime('%Y-%m-%d %H:%M:%S %Z'),
                   'weights': {p: sha256(p) for p in (net_path, clf_path)},
                   'log_checks': checks, 'confusion_val': cm_val.tolist(),
                   'confusion_test': cm_test.tolist(), 'out': npz}, f, indent=1)
    if not all(checks.values()):
        sys.exit('log check failed')


if __name__ == '__main__':
    main()
