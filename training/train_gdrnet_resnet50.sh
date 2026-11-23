#!/bin/bash
# GDRNet ResNet-50 cross-entropy models of the main configuration (seed 42):
#   six multi-source models (lodo-<site>: trained on the other five GDRBench sites, <site> held out)
#   and the pooled model (all6: trained on all six sites).
# Arguments are those recorded in the log.txt Namespace of the original runs (DGDR/main.py, GDRNet, DG mode,
# 5 classes, validation every 10 epochs, 100 epochs, cfg.SEED 42). Run names are the ones the analysis code
# reads from $DR_OUT/runs. Seeds 43 / 44: experiments/E26_seed/run_train.sh. ViT-B/16 / RETFound:
# experiments/E14_backbone_ext/run_all.sh. Single-source models: experiments/E06_single_source_ordinal/.
#
#   GPU=0 DR_OUT=./outputs bash training/train_gdrnet_resnet50.sh
set -uo pipefail
PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DR_OUT=${DR_OUT:-$PROJ/outputs}
DATA_ROOT=$PROJ/datasets/GDRBench
RUNS=$DR_OUT/runs
ALL=(APTOS DEEPDR FGADR IDRID MESSIDOR RLDR)
export CUDA_VISIBLE_DEVICES=${GPU:-0}
mkdir -p "$RUNS"
cd "$PROJ/DGDR"

train() {  # run_name  main.py args...
    local run=$1; shift
    local out=$RUNS/$run
    if [ -e "$out/done" ]; then echo "[skip] $run"; return; fi
    echo "--- $run $(date)"
    python main.py --root "$DATA_ROOT" --algorithm GDRNet --backbone resnet50 --dg_mode DG \
        "$@" --num_classes 5 --val_ep 10 --save_ckpt --output "$out" --override

}

for T in "${ALL[@]}"; do
    SRC=(); for d in "${ALL[@]}"; do [ "$d" != "$T" ] && SRC+=("$d"); done
    train "20260901_GDRNet_ce_resnet50_lodo-$T" --source-domains "${SRC[@]}" --target-domains "$T"
done
# all6: the target argument is required by main.py; APTOS is only its nominal test domain.
train 20260909_GDRNet_ce_resnet50_all6 --source-domains "${ALL[@]}" --target-domains APTOS
