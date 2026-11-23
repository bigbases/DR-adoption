#!/bin/bash
# Train CE baseline on each of 6 domains × 3 backbones (single GPU).
#
# Usage: CUDA_VISIBLE_DEVICES=0 bash experiments/E06_single_source_ordinal/run_ce_single_source_all.sh
#   or:  CUDA_VISIBLE_DEVICES=0 bash experiments/E06_single_source_ordinal/run_ce_single_source_all.sh resnet50
DR_OUT=${DR_OUT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/outputs}  # release: see README, Paths

set -uo pipefail

PROJ_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$PROJ_ROOT"

ALL_DOMAINS=(APTOS DEEPDR FGADR IDRID MESSIDOR RLDR)

if [ $# -ge 1 ]; then
    BACKBONES=("$@")
else
    BACKBONES=(resnet50 vit retfound)
fi

# CUDA probe: abort early if GPU is dead
python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "FATAL: CUDA init failed, aborting."
    exit 1
fi

for BB in "${BACKBONES[@]}"; do
    for SRC in "${ALL_DOMAINS[@]}"; do
        if [ "$BB" = "resnet50" ]; then
            PREFIX=""
        else
            PREFIX="${BB}_"
        fi
        OUTDIR="results/ce/${PREFIX}source_${SRC}"
        DONE="${OUTDIR}/all_domains.npz"

        if [ -f "$DONE" ]; then
            echo "=== [CE $BB $SRC] already done, skipping ==="
            continue
        fi

        # Re-probe GPU before each model
        python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null
        if [ $? -ne 0 ]; then
            echo "FATAL: CUDA init failed before $BB/$SRC, aborting."
            exit 1
        fi

        echo "=== [CE $BB $SRC] begin $(date) ==="
        python experiments/E06_single_source_ordinal/train_ce_single_source.py \
            --source "$SRC" \
            --backbone "$BB" \
            --epochs 100 \
            --lr 1e-3 \
            --batch_size 16 \
            --seed 0 \
            --save_ckpt
        rc=$?
        echo "=== [CE $BB $SRC] end $(date) rc=$rc ==="

        if [ $rc -ne 0 ]; then
            echo "FAILED on $BB/$SRC, stopping."
            exit 1
        fi
    done
done

echo "=== ALL CE TRAINING DONE $(date) ==="
