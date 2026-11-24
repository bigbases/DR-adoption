"""Target-domain logits and GAP features from the GDRNet LODO last-epoch weights.

Input for analyze_ordinal_recalib.py. The multisource GDRNet runs kept no weights; the
label_correction re-runs 20260901_GDRNet_ce_resnet50_lodo-{T} reproduce their logs exactly
(every test confusion matrix, all epochs) and do keep them. `last/` is the
epoch-100 state, the one behind the reported multisource numbers (DGDR/main.py keeps it
because the reported metric is the last-epoch one).

Loader and transform are the training-time test pass for GDRNet:
GDRBench(mode='test', target_domains=[T]) and get_pre_FundusAug's tra_test
(Resize 256, CenterCrop 224, normalize). So argmax of the logits here must give
the epoch-100 test confusion matrix in the run's log.txt; the analysis checks it.

Usage (one GPU):
  CUDA_VISIBLE_DEVICES=0 python training/outputs_multisource.py
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import hashlib
import json
import os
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
RUNS = DR_OUT + '/runs'
RUN_ID = '20260901_GDRNet_ce_resnet50_lodo-{}'
OUT_DIR = DR_OUT + '/results/outputs_multisource/ordinal_recalib/target_outputs'


def build_cfg(target):
    cfg = cfg_default.clone()
    cfg.merge_from_file(os.path.join(REPO, 'DGDR', 'configs', 'datasets', 'GDRBench.yaml'))
    cfg.ALGORITHM = 'GDRNet'
    cfg.BACKBONE = 'resnet50'
    cfg.DATASET.ROOT = DATA_ROOT
    cfg.DATASET.NUM_CLASSES = 5
    cfg.DATASET.SOURCE_DOMAINS = [d for d in ALL_DOMAINS if d != target]
    cfg.DATASET.TARGET_DOMAINS = [target]
    cfg.freeze()
    return cfg


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run_target(target, batch_size):
    cfg = build_cfg(target)
    run_id = RUN_ID.format(target)
    ckpt_dir = os.path.join(RUNS, run_id, 'last')
    net_path = os.path.join(ckpt_dir, 'best_model.pth')
    clf_path = os.path.join(ckpt_dir, 'best_classifier.pth')

    net = models.get_net(cfg)
    clf = models.get_classifier(net.out_features(), cfg)
    net.load_state_dict(torch.load(net_path, map_location='cpu'))
    clf.load_state_dict(torch.load(clf_path, map_location='cpu'))
    net, clf = net.cuda().eval(), clf.cuda().eval()

    _, tra_test, _ = get_pre_FundusAug(cfg)
    ds = GDRBench(root=DATA_ROOT, source_domains=cfg.DATASET.SOURCE_DOMAINS,
                  target_domains=cfg.DATASET.TARGET_DOMAINS, mode='test',
                  trans_basic=tra_test)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    feats, logits, labels = [], [], []
    with torch.no_grad():
        for image, label, domain, _ in loader:
            f = net(image.cuda())
            feats.append(f.cpu().numpy().astype(np.float32))
            logits.append(clf(f).cpu().numpy().astype(np.float32))
            labels.append(label.numpy())
    feats, logits, labels = map(np.concatenate, (feats, logits, labels))

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f'{run_id}.npz')
    np.savez_compressed(out, feats=feats, logits=logits, labels=labels.astype(np.int64),
                        images=np.array([str(p) for p in ds.data]),
                        W=clf.weight.detach().cpu().numpy(),
                        b=clf.bias.detach().cpu().numpy())
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (labels, logits.argmax(1)), 1)
    bacc = float((np.diag(cm) / cm.sum(1)).mean())
    print(f'{target}: n={len(labels)} argmax bAcc={bacc:.4f} -> {out}', flush=True)
    return {'run_id': run_id, 'target': target, 'n': int(len(labels)),
            'argmax_bacc': bacc, 'confusion': cm.tolist(), 'out': out,
            'weights': {p: sha256(p) for p in (net_path, clf_path)}}


def main():
    ap = argparse.ArgumentParser()
    # 16 = cfg.BATCH_SIZE, the batch the training-time test pass used. At 64 the
    # logits move by up to 8e-3 (cuDNN algorithm choice), which flips one
    # near-tie MESSIDOR image (logit gap 1.7e-3) and breaks the log check.
    ap.add_argument('--batch_size', type=int, default=16)
    args = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') != '', 'one GPU'
    t0 = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    rows = [run_target(t, args.batch_size) for t in ALL_DOMAINS]
    with open(os.path.join(OUT_DIR, 'prep_manifest.json'), 'w') as f:
        json.dump({'script': os.path.relpath(__file__, REPO), 'script_sha256': sha256(__file__),
                   'gpu': 'CUDA_VISIBLE_DEVICES=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''), 'start': t0,
                   'finish': time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'targets': rows}, f, indent=1)


if __name__ == '__main__':
    main()
