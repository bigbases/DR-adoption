"""Few-shot correction for CE models.

Two methods:
  A) Bias-only: freeze source FC weights, optimize 5 bias terms
  B) Full FC head: fine-tune entire nn.Linear(feat_dim, 5) from source init

Both operate on pre-extracted features from all_domains.npz (no GPU inference).
Same few-shot protocol as fewshot_correction.py: k per class, 50 seeds,
evaluate on held-out target samples.

Usage:
  python analysis/lib_recal_ce.py
  python analysis/lib_recal_ce.py --backbone vit
  python analysis/lib_recal_ce.py --backbone retfound
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score

PROJ = PROJ_ROOT
ALL_DOMAINS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
K = 5
K_SHOTS = [1, 5, 10, 20]
N_SEEDS = 50
P = lambda *a, **kw: print(*a, **kw, flush=True)


def result_dir(source, backbone='resnet50'):
    prefix = '' if backbone == 'resnet50' else f'{backbone}_'
    return os.path.join(DR_OUT, 'results', 'single_source', 'ce', f'{prefix}source_{source}')


def load_data(source, backbone='resnet50'):
    path = os.path.join(result_dir(source, backbone), 'all_domains.npz')
    d = np.load(path)
    return {
        'feats': d['feats'],
        'logits': d['logits'],
        'labels': d['labels'].astype(int),
        'domains': d['domains'].astype(int),
        'domain_names': list(d['domain_names']),
    }


def load_head_weights(source, backbone='resnet50'):
    head_path = os.path.join(result_dir(source, backbone), 'best_head.pth')
    state = torch.load(head_path, map_location='cpu')
    return state['weight'].numpy(), state['bias'].numpy()


def sample_fewshot(labels, k, rng):
    shot_idx = []
    for c in range(K):
        c_indices = np.where(labels == c)[0]
        n_sample = min(k, len(c_indices))
        if n_sample > 0:
            chosen = rng.choice(c_indices, size=n_sample, replace=False)
            shot_idx.extend(chosen.tolist())
    return np.array(shot_idx)


def optimize_bias_only(W_source, feats_shot, labels_shot, max_iter=200):
    """Freeze W_source, optimize bias only via LBFGS."""
    feat_dim = W_source.shape[1]
    W = torch.tensor(W_source, dtype=torch.float32)
    X = torch.tensor(feats_shot, dtype=torch.float32)
    y = torch.tensor(labels_shot, dtype=torch.long)
    b = torch.zeros(K, requires_grad=True)

    opt = torch.optim.LBFGS([b], lr=0.1, max_iter=max_iter,
                            tolerance_grad=1e-9, tolerance_change=1e-11)

    def closure():
        opt.zero_grad()
        logits = X @ W.t() + b
        loss = F.cross_entropy(logits, y)
        loss.backward()
        return loss

    opt.step(closure)
    return b.detach().numpy()


def optimize_full_head(W_init, b_init, feats_shot, labels_shot,
                       max_iter=300, wd=1e-3):
    """Fine-tune full FC head (weight + bias) from source init."""
    X = torch.tensor(feats_shot, dtype=torch.float32)
    y = torch.tensor(labels_shot, dtype=torch.long)
    W = torch.tensor(W_init, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(b_init, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.LBFGS([W, b], lr=0.1, max_iter=max_iter,
                            tolerance_grad=1e-9, tolerance_change=1e-11)

    def closure():
        opt.zero_grad()
        logits = X @ W.t() + b
        loss = F.cross_entropy(logits, y) + wd * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def predict_ce(feats, W, b):
    logits = feats @ W.T + b
    return logits.argmax(axis=1)


def run_one_pair(data, source, target, backbone):
    dnames = data['domain_names']
    tgt_idx = dnames.index(target)
    tgt_mask = data['domains'] == tgt_idx

    tgt_feats = data['feats'][tgt_mask]
    tgt_labels = data['labels'][tgt_mask]
    tgt_logits = data['logits'][tgt_mask]

    W_src, b_src = load_head_weights(source, backbone)

    result = {
        'source': source,
        'target': target,
        'n_target': int(tgt_mask.sum()),
        'class_counts': np.bincount(tgt_labels, minlength=K).tolist(),
    }

    # Raw baseline
    raw_preds = tgt_logits.argmax(axis=1)
    result['raw_bacc'] = float(balanced_accuracy_score(tgt_labels, raw_preds))
    result['raw_f1'] = float(f1_score(tgt_labels, raw_preds, average='macro',
                                       labels=list(range(K)), zero_division=0))

    result['bias_only'] = {}
    result['full_head'] = {}

    for k in K_SHOTS:
        bias_baccs, bias_f1s = [], []
        full_baccs, full_f1s = [], []

        for seed in range(N_SEEDS):
            rng = np.random.RandomState(seed)
            shot_idx = sample_fewshot(tgt_labels, k, rng)

            test_mask = np.ones(len(tgt_feats), dtype=bool)
            test_mask[shot_idx] = False

            feats_shot = tgt_feats[shot_idx]
            labels_shot = tgt_labels[shot_idx]
            feats_test = tgt_feats[test_mask]
            labels_test = tgt_labels[test_mask]

            if len(labels_test) == 0:
                continue

            # A) Bias-only
            b_opt = optimize_bias_only(W_src, feats_shot, labels_shot)
            preds_b = predict_ce(feats_test, W_src, b_opt)
            bias_baccs.append(float(balanced_accuracy_score(labels_test, preds_b)))
            bias_f1s.append(float(f1_score(labels_test, preds_b, average='macro',
                                           labels=list(range(K)), zero_division=0)))

            # B) Full head
            W_opt, b_full = optimize_full_head(W_src, b_src, feats_shot, labels_shot)
            preds_f = predict_ce(feats_test, W_opt, b_full)
            full_baccs.append(float(balanced_accuracy_score(labels_test, preds_f)))
            full_f1s.append(float(f1_score(labels_test, preds_f, average='macro',
                                           labels=list(range(K)), zero_division=0)))

        result['bias_only'][k] = {
            'mean_bacc': float(np.mean(bias_baccs)),
            'std_bacc': float(np.std(bias_baccs)),
            'mean_f1': float(np.mean(bias_f1s)),
            'std_f1': float(np.std(bias_f1s)),
        }
        result['full_head'][k] = {
            'mean_bacc': float(np.mean(full_baccs)),
            'std_bacc': float(np.std(full_baccs)),
            'mean_f1': float(np.mean(full_f1s)),
            'std_f1': float(np.std(full_f1s)),
        }

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', default='resnet50',
                    choices=['resnet50', 'vit', 'retfound'])
    args = ap.parse_args()

    all_results = []

    for source in ALL_DOMAINS:
        npz_path = os.path.join(result_dir(source, args.backbone), 'all_domains.npz')
        if not os.path.exists(npz_path):
            P(f'SKIP {source}: no npz')
            continue

        data = load_data(source, args.backbone)
        P(f'\n=== Source: {source} ({args.backbone}) ===')

        for target in ALL_DOMAINS:
            if target == source:
                continue
            r = run_one_pair(data, source, target, args.backbone)
            all_results.append(r)

            bo = r['bias_only']
            fh = r['full_head']
            P(f'  {source}->{target}: raw={r["raw_bacc"]:.3f}  '
              f'bias k1={bo[1]["mean_bacc"]:.3f} k10={bo[10]["mean_bacc"]:.3f} k20={bo[20]["mean_bacc"]:.3f}  '
              f'full k1={fh[1]["mean_bacc"]:.3f} k10={fh[10]["mean_bacc"]:.3f} k20={fh[20]["mean_bacc"]:.3f}')

    # Summary
    P(f'\n{"="*90}')
    P(f'AGGREGATE SUMMARY ({args.backbone})')
    P(f'{"="*90}')

    raw_baccs = [r['raw_bacc'] for r in all_results]
    P(f'\n{"Method":25s} {"mean bAcc":>10s} {"Δ vs raw":>10s} {"wins":>8s}')
    P('-' * 60)
    P(f'{"Raw CE":25s} {np.mean(raw_baccs):10.4f} {"—":>10s} {"—":>8s}')

    for method in ['bias_only', 'full_head']:
        for k in K_SHOTS:
            vals = [r[method][k]['mean_bacc'] for r in all_results]
            delta = np.mean(vals) - np.mean(raw_baccs)
            wins = sum(1 for v, raw in zip(vals, raw_baccs) if v > raw)
            label = f'{method} k={k}'
            P(f'{label:25s} {np.mean(vals):10.4f} {delta:+10.4f} {wins:>5}/{len(all_results)}')

    # Save
    out_path = os.path.join(DR_OUT, 'results', 'single_source', 'label_correction',
                            f'fewshot_ce_{args.backbone}.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    def _convert(obj):
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(type(obj))

    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=_convert)
    P(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
