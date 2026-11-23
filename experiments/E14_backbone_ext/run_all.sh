#!/bin/bash
# E14 stage 2 + 3 driver. one GPU.
#   stage 2: GDRNet LODO x6 (ViT-B/16) -> LODO x6 (RETFound) -> all6 ViT -> all6 RETFound,
#            each followed by per-image outputs on the six GDRBench domains
#   stage 3: DDR inference for e14 (14) + existing GDRNet ResNet-50 (7) + single-source (36)
# Arguments are those of the ResNet-50 runs (E01 train_gdrnet_lodo.sh / E09
# train_multidomain.sh, see their log.txt Namespace) with --backbone/--output changed.
# A run whose <out>/done exists is skipped (resume); a run dir without done is
# one of ours that died, and main.py restarts it from scratch.
#
#   setsid nohup bash experiments/E14_backbone_ext/run_all.sh > ${DR_OUT}/analyses/E14/driver.out 2>&1 &
DR_OUT=${DR_OUT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/outputs}  # release: see README, Paths
set -uo pipefail

PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DATA_ROOT=$PROJ/datasets/GDRBench
RUNS=${DR_OUT}/runs
DATE=20260930
E14=$PROJ/experiments/E14_backbone_ext
LOG=${DR_OUT}/analyses/E14/driver.log
ALL=(APTOS DEEPDR FGADR IDRID MESSIDOR RLDR)
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HUB_OFFLINE=1
mkdir -p ${DR_OUT}/analyses/E14/stdout
echo "=== START $(date) ===" >> "$LOG"

train_one() {  # bb setting sources... -- targets...
    local bb=$1 setting=$2; shift 2
    local run=${DATE}_GDRNet_ce_${bb}_${setting}
    local out=$RUNS/$run
    if [ -e "$out/done" ]; then echo "[skip done] $run" >> "$LOG"; return; fi
    echo "--- [$run] train begin $(date) ---" >> "$LOG"
    python "$E14/train_gdrnet_ext.py" "$bb" \
        --root "$DATA_ROOT" --algorithm GDRNet --backbone "$bb" --dg_mode DG \
        "$@" --num_classes 5 --val_ep 10 --save_ckpt \
        --output "$out" --override > "${DR_OUT}/analyses/E14/stdout/$run.txt" 2>&1
    local rc=$?
    echo "--- [$run] train end $(date) rc=$rc ---" >> "$LOG"
    if [ $rc -eq 0 ] && [ -e "$out/last/best_model.pth" ]; then
        OMP_NUM_THREADS=1 python "$E14/infer_outputs.py" --models "$run" \
            --domains "${ALL[@]}" --tag "six_$run" >> "$LOG" 2>&1
        echo "--- [$run] outputs rc=$? $(date) ---" >> "$LOG"
    fi
}

for bb in vit retfound; do
    for T in "${ALL[@]}"; do
        SRC=(); for d in "${ALL[@]}"; do [ "$d" != "$T" ] && SRC+=("$d"); done
        train_one "$bb" "lodo-$T" --source-domains "${SRC[@]}" --target-domains "$T"
    done
done
for bb in vit retfound; do
    train_one "$bb" all6 --source-domains "${ALL[@]}" --target-domains APTOS
done

echo "--- [stage3 DDR] begin $(date) ---" >> "$LOG"
OMP_NUM_THREADS=1 python "$E14/infer_outputs.py" --models e14,gdrnet,single \
    --domains DDR --tag DDR >> "$LOG" 2>&1
echo "--- [stage3 DDR] end rc=$? $(date) ---" >> "$LOG"
echo "=== END $(date) ===" >> "$LOG"
