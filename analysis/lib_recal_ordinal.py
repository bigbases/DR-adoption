"""Stage 3: Few-shot grade boundary correction on CORAL severity scores.

For each source CORAL model, measures how few labeled target samples
are needed to recalibrate grade boundaries and recover bAcc.

Usage:
  python analysis/lib_recal_ordinal.py
  python analysis/lib_recal_ordinal.py --source APTOS
  python analysis/lib_recal_ordinal.py --backbone vit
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
from sklearn.metrics import balanced_accuracy_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJ = PROJ_ROOT
ALL_DOMAINS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
K = 5
GRADE_NAMES = ['nodr', 'mild', 'moderate', 'severe', 'pdr']
K_SHOTS = [1, 3, 5, 10, 20]
N_SEEDS = 50


def _result_dir(source, backbone='resnet50'):
    if backbone == 'resnet50':
        return os.path.join(DR_OUT, 'results', 'single_source', 'coral', f'source_{source}')
    return os.path.join(DR_OUT, 'results', 'single_source', 'coral', f'{backbone}_source_{source}')


def load_data(source, backbone='resnet50'):
    path = os.path.join(_result_dir(source, backbone), 'all_domains.npz')
    f = np.load(path)
    logits = f['logits']
    probs = 1 / (1 + np.exp(-logits))
    severity = probs.sum(axis=1)
    raw_preds = (probs > 0.5).sum(axis=1)
    return {
        'severity': severity,
        'raw_preds': raw_preds,
        'labels': f['labels'].astype(int),
        'domains': f['domains'].astype(int),
        'domain_names': list(f['domain_names']),
    }


def predict_with_boundaries(severity, boundaries):
    """Assign grades using 4 severity boundaries."""
    preds = np.zeros(len(severity), dtype=int)
    for b in boundaries:
        preds += (severity > b).astype(int)
    return preds


def estimate_boundaries_midpoint(severity, labels):
    """Estimate grade boundaries as midpoints of consecutive grade mean severities."""
    grade_means = []
    for c in range(K):
        mask = labels == c
        if mask.sum() > 0:
            grade_means.append(float(severity[mask].mean()))
        else:
            grade_means.append(None)

    # Fill gaps by interpolation if a grade has no samples
    for i in range(K):
        if grade_means[i] is None:
            left = next((grade_means[j] for j in range(i - 1, -1, -1) if grade_means[j] is not None), 0.0)
            right = next((grade_means[j] for j in range(i + 1, K) if grade_means[j] is not None), 4.0)
            grade_means[i] = (left + right) / 2

    boundaries = []
    for c in range(K - 1):
        boundaries.append((grade_means[c] + grade_means[c + 1]) / 2)
    return boundaries


def oracle_boundaries(severity, labels):
    """Find optimal boundaries by grid search on full target data."""
    best_bacc = -1
    best_bounds = [0.5, 1.5, 2.5, 3.5]

    candidates = np.linspace(severity.min(), severity.max(), 200)

    # Greedy sequential optimization: optimize each boundary independently
    bounds = list(estimate_boundaries_midpoint(severity, labels))

    for iteration in range(3):
        for bi in range(K - 1):
            best_b = bounds[bi]
            best_score = -1
            for cand in candidates:
                trial = list(bounds)
                trial[bi] = cand
                if bi > 0 and trial[bi] <= trial[bi - 1]:
                    continue
                if bi < K - 2 and trial[bi] >= trial[bi + 1]:
                    continue
                preds = predict_with_boundaries(severity, trial)
                score = balanced_accuracy_score(labels, preds)
                if score > best_score:
                    best_score = score
                    best_b = cand
            bounds[bi] = best_b

    return bounds


def quantile_boundaries(severity):
    """Split severity into K equal-frequency bins (no labels needed)."""
    boundaries = []
    for c in range(1, K):
        boundaries.append(float(np.percentile(severity, 100 * c / K)))
    return boundaries


def run_one_pair(data, source, target, backbone):
    """Run few-shot correction for one source→target pair."""
    dnames = data['domain_names']
    src_idx = dnames.index(source)
    tgt_idx = dnames.index(target)

    tgt_mask = data['domains'] == tgt_idx
    tgt_sev = data['severity'][tgt_mask]
    tgt_labels = data['labels'][tgt_mask]
    tgt_raw_preds = data['raw_preds'][tgt_mask]

    result = {
        'source': source,
        'target': target,
        'n_target': int(tgt_mask.sum()),
        'class_counts': np.bincount(tgt_labels, minlength=K).tolist(),
    }

    # Raw CORAL baseline (no correction)
    result['raw_bacc'] = float(balanced_accuracy_score(tgt_labels, tgt_raw_preds))

    # Quantile baseline (no labels)
    q_bounds = quantile_boundaries(tgt_sev)
    q_preds = predict_with_boundaries(tgt_sev, q_bounds)
    result['quantile_bacc'] = float(balanced_accuracy_score(tgt_labels, q_preds))

    # Oracle (all labels)
    o_bounds = oracle_boundaries(tgt_sev, tgt_labels)
    o_preds = predict_with_boundaries(tgt_sev, o_bounds)
    result['oracle_bacc'] = float(balanced_accuracy_score(tgt_labels, o_preds))
    result['oracle_boundaries'] = o_bounds

    # Few-shot correction
    result['fewshot'] = {}
    for k in K_SHOTS:
        baccs = []
        for seed in range(N_SEEDS):
            rng = np.random.RandomState(seed)

            # Sample k per grade (or all available if < k)
            shot_idx = []
            for c in range(K):
                c_indices = np.where(tgt_labels == c)[0]
                n_avail = len(c_indices)
                n_sample = min(k, n_avail)
                if n_sample > 0:
                    chosen = rng.choice(c_indices, size=n_sample, replace=False)
                    shot_idx.extend(chosen.tolist())

            shot_idx = np.array(shot_idx)
            test_mask = np.ones(len(tgt_sev), dtype=bool)
            test_mask[shot_idx] = False

            # Estimate boundaries from few-shot samples
            bounds = estimate_boundaries_midpoint(tgt_sev[shot_idx], tgt_labels[shot_idx])

            # Predict on test set
            preds = predict_with_boundaries(tgt_sev[test_mask], bounds)
            bacc = balanced_accuracy_score(tgt_labels[test_mask], preds)
            baccs.append(bacc)

        result['fewshot'][k] = {
            'mean_bacc': float(np.mean(baccs)),
            'std_bacc': float(np.std(baccs)),
            'min_bacc': float(np.min(baccs)),
            'max_bacc': float(np.max(baccs)),
        }

    return result


def run_all(backbone):
    all_results = []
    for source in ALL_DOMAINS:
        path = os.path.join(_result_dir(source, backbone), 'all_domains.npz')
        if not os.path.exists(path):
            print(f'  skipping {source}: not found')
            continue

        data = load_data(source, backbone)
        print(f'\n=== Source: {source} ({backbone}) ===')

        for target in ALL_DOMAINS:
            if target == source:
                continue
            r = run_one_pair(data, source, target, backbone)
            all_results.append(r)

            fs = r['fewshot']
            print(f'  {source}->{target}: raw={r["raw_bacc"]:.3f}  '
                  f'q={r["quantile_bacc"]:.3f}  '
                  f'k1={fs[1]["mean_bacc"]:.3f}  '
                  f'k5={fs[5]["mean_bacc"]:.3f}  '
                  f'k20={fs[20]["mean_bacc"]:.3f}  '
                  f'oracle={r["oracle_bacc"]:.3f}')

    return all_results


def print_summary(results):
    print(f'\n{"="*90}')
    print('AGGREGATE SUMMARY')
    print(f'{"="*90}')

    raw_baccs = [r['raw_bacc'] for r in results]
    q_baccs = [r['quantile_bacc'] for r in results]
    oracle_baccs = [r['oracle_bacc'] for r in results]

    print(f'\n{"Method":20s} {"mean bAcc":>10s} {"std":>8s} {"min":>8s} {"max":>8s}  '
          f'{"Δ vs raw":>10s}')
    print('-' * 70)
    print(f'{"Raw CORAL":20s} {np.mean(raw_baccs):10.4f} {np.std(raw_baccs):8.4f} '
          f'{np.min(raw_baccs):8.4f} {np.max(raw_baccs):8.4f}  {"—":>10s}')
    print(f'{"Quantile (no label)":20s} {np.mean(q_baccs):10.4f} {np.std(q_baccs):8.4f} '
          f'{np.min(q_baccs):8.4f} {np.max(q_baccs):8.4f}  '
          f'{np.mean(q_baccs)-np.mean(raw_baccs):+10.4f}')

    for k in K_SHOTS:
        k_baccs = [r['fewshot'][k]['mean_bacc'] for r in results]
        print(f'{"k="+str(k):20s} {np.mean(k_baccs):10.4f} {np.std(k_baccs):8.4f} '
              f'{np.min(k_baccs):8.4f} {np.max(k_baccs):8.4f}  '
              f'{np.mean(k_baccs)-np.mean(raw_baccs):+10.4f}')

    print(f'{"Oracle (all labels)":20s} {np.mean(oracle_baccs):10.4f} {np.std(oracle_baccs):8.4f} '
          f'{np.min(oracle_baccs):8.4f} {np.max(oracle_baccs):8.4f}  '
          f'{np.mean(oracle_baccs)-np.mean(raw_baccs):+10.4f}')

    # Win rate vs raw
    print(f'\nWin rate vs raw (per source-target pair):')
    for k in K_SHOTS:
        wins = sum(1 for r in results if r['fewshot'][k]['mean_bacc'] > r['raw_bacc'])
        print(f'  k={k:2d}: {wins}/{len(results)}')
    wins_o = sum(1 for r in results if r['oracle_bacc'] > r['raw_bacc'])
    print(f'  oracle: {wins_o}/{len(results)}')


def plot_results(results, backbone, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # --- Plot 1: bAcc vs k ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    raw_mean = np.mean([r['raw_bacc'] for r in results])
    q_mean = np.mean([r['quantile_bacc'] for r in results])
    oracle_mean = np.mean([r['oracle_bacc'] for r in results])

    k_means = [np.mean([r['fewshot'][k]['mean_bacc'] for r in results]) for k in K_SHOTS]
    k_stds = [np.std([r['fewshot'][k]['mean_bacc'] for r in results]) for k in K_SHOTS]

    ax1.axhline(raw_mean, color='gray', linestyle='--', label=f'Raw CORAL ({raw_mean:.3f})')
    ax1.axhline(q_mean, color='orange', linestyle=':', label=f'Quantile ({q_mean:.3f})')
    ax1.axhline(oracle_mean, color='green', linestyle='--', label=f'Oracle ({oracle_mean:.3f})')

    ax1.errorbar(K_SHOTS, k_means, yerr=k_stds, marker='o', linewidth=2,
                 color='steelblue', capsize=5, label='Few-shot correction')

    ax1.set_xlabel('k (shots per grade)')
    ax1.set_ylabel('Mean bAcc (across 30 pairs)')
    ax1.set_title(f'Few-shot boundary correction  |  {backbone}', fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(K_SHOTS)

    # Per source-target lines (faded)
    for r in results:
        ks_bacc = [r['fewshot'][k]['mean_bacc'] for k in K_SHOTS]
        ax1.plot(K_SHOTS, ks_bacc, alpha=0.15, color='steelblue', linewidth=0.5)

    # --- Plot 2: Improvement heatmap (k=5) ---
    sources = ALL_DOMAINS
    targets = ALL_DOMAINS
    matrix = np.full((len(sources), len(targets)), np.nan)

    for r in results:
        si = sources.index(r['source'])
        ti = targets.index(r['target'])
        matrix[si, ti] = r['fewshot'][5]['mean_bacc'] - r['raw_bacc']

    vmax = np.nanmax(np.abs(matrix))
    im = ax2.imshow(matrix, cmap='RdYlGn', vmin=-vmax, vmax=vmax, aspect='auto')

    ax2.set_xticks(range(len(targets)))
    ax2.set_xticklabels(targets, fontsize=9, rotation=45)
    ax2.set_yticks(range(len(sources)))
    ax2.set_yticklabels(sources, fontsize=9)
    ax2.set_xlabel('Target')
    ax2.set_ylabel('Source')
    ax2.set_title(f'bAcc improvement at k=5\n(few-shot − raw)', fontweight='bold')

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if not np.isnan(v):
                ax2.text(j, i, f'{v:+.3f}', ha='center', va='center', fontsize=7,
                         color='white' if abs(v) > vmax * 0.6 else 'black')

    plt.colorbar(im, ax=ax2, shrink=0.8, label='Δ bAcc')

    fig.suptitle(f'Stage 3: Few-Shot Grade Boundary Correction  |  {backbone}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(out_dir, f'fewshot_bAcc_vs_k_{backbone}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {path}')

    # --- Plot 3: Per-k improvement distribution ---
    fig, axes = plt.subplots(1, len(K_SHOTS), figsize=(4 * len(K_SHOTS), 5), sharey=True)

    for ax, k in zip(axes, K_SHOTS):
        improvements = [r['fewshot'][k]['mean_bacc'] - r['raw_bacc'] for r in results]
        colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in improvements]
        ax.barh(range(len(improvements)), improvements, color=colors, alpha=0.7)
        ax.axvline(0, color='black', linewidth=1)
        ax.set_title(f'k={k}', fontweight='bold')
        n_pos = sum(1 for v in improvements if v > 0)
        ax.text(0.95, 0.05, f'{n_pos}/{len(improvements)} +',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
                fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

        if ax == axes[0]:
            labels_list = [f'{r["source"][:3]}→{r["target"][:3]}' for r in results]
            ax.set_yticks(range(len(labels_list)))
            ax.set_yticklabels(labels_list, fontsize=6)
            ax.set_ylabel('Source → Target')
        ax.set_xlabel('Δ bAcc')

    fig.suptitle(f'Per-pair bAcc improvement  |  {backbone}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(out_dir, f'fewshot_improvement_per_k_{backbone}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', default='resnet50',
                    choices=['resnet50', 'vit', 'retfound'])
    ap.add_argument('--source', default=None, choices=ALL_DOMAINS)
    args = ap.parse_args()

    results = run_all(args.backbone)
    print_summary(results)

    out_dir = os.path.join(DR_OUT, 'results', 'single_source', 'figures')
    plot_results(results, args.backbone, out_dir)

    # Save raw results
    suffix = f'_{args.backbone}' if args.backbone != 'resnet50' else ''
    out_json = os.path.join(DR_OUT, 'results', 'single_source', 'coral', f'fewshot_correction{suffix}.json')

    def _convert(obj):
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(type(obj))

    with open(out_json, 'w') as fh:
        json.dump(results, fh, indent=2, default=_convert)
    print(f'  wrote {out_json}')


if __name__ == '__main__':
    main()
