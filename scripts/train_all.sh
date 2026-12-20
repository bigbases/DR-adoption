#!/usr/bin/env bash
# Every model in the paper and its per-image outputs (one GPU). Sections run in this order; pass names to run
# only some of them:  GPU=0 bash scripts/train_all.sh [resnet50 outputs single_source backbones seeds nmc finetune]
#   resnet50       GDRNet ResNet-50, seed 42: lodo-<site> x 6 (multi-source) and all6 (pooled)
#   outputs        their per-image outputs on the GDRBench sites (multi-source on the held-out site, pooled on all six)
#   single_source  single-source ERM models (cross-entropy and ordinal heads; ResNet-50, ViT-B/16, RETFound)
#   backbones      GDRNet ViT-B/16 and RETFound, per-image outputs, and DDR outputs of every model
#   seeds          GDRNet ResNet-50 seeds 43 / 44 and their outputs
#   nmc            NMC images prepared (scripts/pipeline.sh data_nmc) and every model run on them
#   finetune       full fine-tuning on the adjustment side (needs the units from analysis/rq1_finetune_units.py)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DR_OUT=${DR_OUT:-$PWD/outputs} DR_PROJ=${DR_PROJ:-$PWD} CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HUB_OFFLINE=1
PYTHON=${PYTHON:-python}
SECTIONS=${*:-resnet50 outputs single_source backbones seeds nmc finetune}
for s in $SECTIONS; do
    echo "=== $s ($(date '+%F %T'))"
    case $s in
        resnet50)      GPU=$CUDA_VISIBLE_DEVICES bash training/train_gdrnet_resnet50.sh ;;
        outputs)       "$PYTHON" training/outputs_multisource.py; "$PYTHON" training/outputs_pooled.py ;;
        single_source) bash training/train_single_source.sh; bash training/train_single_source_ordinal.sh ;;
        backbones)     GPU=$CUDA_VISIBLE_DEVICES bash training/train_gdrnet_backbones.sh ;;
        seeds)         GPU=$CUDA_VISIBLE_DEVICES bash training/train_gdrnet_seeds.sh ;;
        nmc)           OMP_NUM_THREADS=1 "$PYTHON" training/infer_nmc.py run ;;
        finetune)      OMP_NUM_THREADS=1 "$PYTHON" training/finetune.py run ;;
        *) echo "unknown section $s"; exit 1 ;;
    esac
done
