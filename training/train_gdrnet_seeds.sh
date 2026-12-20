#!/bin/bash
# seeds tasks 1-2 (one GPU): GDRNet ResNet-50 lodo x6 + all6 with seeds 43 and 44, then per-image outputs.
# Same main.py arguments as the original runs (20260901_GDRNet_ce_resnet50_lodo-*, 20260909_GDRNet_ce_resnet50_all6)
# except --output; the seed is set by training/train_gdrnet_seed.py. A run with a `done` file is skipped.
#   setsid nohup bash training/train_gdrnet_seeds.sh > ${DR_OUT}/results/seeds/train_log/driver.out 2>&1 &
DR_OUT=${DR_OUT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/outputs}  # release: see README, Paths
set -uo pipefail
PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_ROOT=$PROJ/datasets/GDRBench
LOG=${DR_OUT}/results/seeds/train_log/driver.log
ALL=(APTOS DEEPDR FGADR IDRID MESSIDOR RLDR)
DATE=20261013
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HUB_OFFLINE=1
mkdir -p ${DR_OUT}/results/seeds/train_log
echo "=== START $(date) ===" >> "$LOG"

train() {  # seed setting sources... -- targets
    local seed=$1 setting=$2; shift 2
    local run=${DATE}_GDRNet_ce_resnet50_${setting}
    local out=${DR_OUT}/runs/seeds/s${seed}/$run
    if [ -e "$out/done" ]; then echo "[skip done] s$seed $run" >> "$LOG"; return; fi
    mkdir -p "$(dirname "$out")"
    echo "--- [s$seed $run] begin $(date) ---" >> "$LOG"
    python "$PROJ/training/train_gdrnet_seed.py" "$seed" --root "$DATA_ROOT" --algorithm GDRNet --backbone resnet50 --dg_mode DG \
        "$@" --num_classes 5 --val_ep 10 --save_ckpt --output "$out" --override \
        > "${DR_OUT}/results/seeds/train_log/s${seed}_${run}.stdout.txt" 2>&1
    local rc=$?
    echo "--- [s$seed $run] end $(date) rc=$rc ---" >> "$LOG"
}

for seed in 43 44; do
    for T in "${ALL[@]}"; do
        SRC=(); for d in "${ALL[@]}"; do [ "$d" != "$T" ] && SRC+=("$d"); done
        train $seed "lodo-$T" --source-domains "${SRC[@]}" --target-domains "$T"
    done
    train $seed all6 --source-domains "${ALL[@]}" --target-domains APTOS
done
echo "--- [infer] begin $(date) ---" >> "$LOG"
OMP_NUM_THREADS=1 python "$PROJ/training/infer_seeds.py" >> "$LOG" 2>&1
echo "--- [infer] end rc=$? $(date) ---" >> "$LOG"
echo "=== END $(date) ===" >> "$LOG"
