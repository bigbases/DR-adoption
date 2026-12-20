#!/bin/bash
# Train CORAL on each of 6 domains sequentially (single GPU).
# Then run cross-domain alignment analysis.
#
# Usage: CUDA_VISIBLE_DEVICES=0 bash training/train_single_source_ordinal.sh
DR_OUT=${DR_OUT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/outputs}  # release: see README, Paths

set -uo pipefail

PROJ_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJ_ROOT"

ALL_DOMAINS=(APTOS DEEPDR FGADR IDRID MESSIDOR RLDR)

for SRC in "${ALL_DOMAINS[@]}"; do
    OUTDIR="results/coral/source_${SRC}"
    DONE="${OUTDIR}/all_domains.npz"

    if [ -f "$DONE" ]; then
        echo "=== $SRC already done, skipping ==="
        continue
    fi

    echo "=== [CORAL $SRC] begin $(date) ==="
    python training/train_single_source_ordinal.py \
        --source "$SRC" \
        --epochs 100 \
        --lr 1e-3 \
        --batch_size 16 \
        --seed 0
    rc=$?
    echo "=== [CORAL $SRC] end $(date) rc=$rc ==="

    if [ $rc -ne 0 ]; then
        echo "FAILED on $SRC, stopping."
        exit 1
    fi
done

echo ""
echo "=== Running alignment analysis ==="

echo "=== ALL DONE $(date) ==="
