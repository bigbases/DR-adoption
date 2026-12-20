#!/usr/bin/env bash
# Worked example on a public dataset: the procedure applied at APTOS as the receiving site, with the external
# model trained on the other five GDRBench sites (GDRNet ResNet-50, seed 42; run 20260901_GDRNet_ce_resnet50_lodo-APTOS).
#
#   GPU=0 bash examples/aptos/run_example.sh
#
# Needs the GDRBench images prepared as in README section Data (bash data_prep/prepare_gdrbench.sh) and one GPU.
# Training takes the arguments of training/train_gdrnet_resnet50.sh. Output: examples/aptos/report/report.md.
# The paper reports APTOS as a threshold problem for this model (Table "Step 1 diagnosis").
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export DR_OUT=${DR_OUT:-$PWD/outputs} DR_PROJ=${DR_PROJ:-$PWD} CUDA_VISIBLE_DEVICES=${GPU:-0}
PYTHON=${PYTHON:-python}
RUN=20260901_GDRNet_ce_resnet50_lodo-APTOS
HERE=examples/aptos
[ -d DGDR ] || bash scripts/setup_dgdr.sh

# 1. External model: trained on DeepDR, FGADR, IDRiD, Messidor-2 and Retinal-Lesions (skipped if already trained)
if [ ! -e "$DR_OUT/runs/$RUN/done" ]; then
    (cd DGDR && "$PYTHON" main.py --root "$DR_PROJ/datasets/GDRBench" --algorithm GDRNet --backbone resnet50 \
        --dg_mode DG --source-domains DEEPDR FGADR IDRID MESSIDOR RLDR --target-domains APTOS \
        --num_classes 5 --val_ep 10 --save_ckpt --output "$DR_OUT/runs/$RUN" --override)
fi

# 2. Its outputs on the APTOS images
NPZ=$DR_OUT/results/outputs_multisource/ordinal_recalib/target_outputs/$RUN.npz
[ -e "$NPZ" ] || "$PYTHON" -c "import sys; sys.path.insert(0, 'training'); import outputs_multisource as m; m.run_target('APTOS', 16)"

# 3. Input CSV of the procedure (image_id, grade, p0-p4) and the report
"$PYTHON" procedure/from_npz.py "$NPZ" "$HERE/aptos_input.csv"
"$PYTHON" procedure/adoption_check.py --input "$HERE/aptos_input.csv" --out "$HERE/report"
