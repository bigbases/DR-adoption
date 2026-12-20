#!/usr/bin/env bash
# Sourced by the reproduce_*.sh scripts. Each analysis step runs once: a step whose marker
# $DR_OUT/logs/done_<step> exists is skipped, so the scripts can be run in any order.
#   DR_OUT   outputs, results and model weights   (default ./outputs)
#   DR_PROJ  folder holding datasets/             (default: the repository)
#   PROCS    worker processes for the bootstrap   (default 40)
#   PYTHON
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DR_OUT=${DR_OUT:-$PWD/outputs} DR_PROJ=${DR_PROJ:-$PWD}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON=${PYTHON:-python}
P=${PROCS:-40}
LOGS=$DR_OUT/logs
mkdir -p "$LOGS" "$DR_OUT/results"

# the frozen analysis plans next to the results they govern (checked by sha256 before every analysis)
for d in preregistration/*/; do
    n=$(basename "$d")
    [ -e "$DR_OUT/results/$n/.plans_copied" ] && continue
    mkdir -p "$DR_OUT/results/$n" && cp -rn "$d". "$DR_OUT/results/$n/" && touch "$DR_OUT/results/$n/.plans_copied"
done

step() {  # step <name> <script> [args...]
    local n=$1; shift
    [ -e "$LOGS/done_$n" ] && return 0
    echo "[$(date '+%F %T')] $n: $*"
    "$PYTHON" "$@" > "$LOGS/$n.log" 2>&1 || { echo "  failed, see $LOGS/$n.log"; tail -5 "$LOGS/$n.log"; exit 1; }
    touch "$LOGS/done_$n"
}

# ---- data (CPU)
data_lesions() {     # official DDR / IDRiD lesion releases linked to the GDRBench images
    step lesion_idrid data_prep/lesion_releases.py idrid
    step lesion_ddr data_prep/lesion_releases.py ddr
}
data_nmc() {         # NMC labels, stages, exclusions, 20 patient-level splits, GDRBench-format images
    step nmc_labels data_prep/nmc_labels.py
    step nmc_splits data_prep/nmc_splits.py
    step nmc_images data_prep/nmc_images.py --procs 8
    step nmc_final data_prep/nmc_final_labels.py
}

# ---- analyses (CPU; they read the per-image outputs written by scripts/train_all.sh)
recalibration() {    # threshold-problem branch: splits, k-shot draws and every recalibration method, per image
    step recal_bench analysis/rq1_recal_benchmark.py
    step recal_bench_w analysis/rq1_recal_benchmark_weighted.py
    step recal_per_image analysis/rq1_recal_per_image.py all --procs $P
}
lesion_features() {  # Retinal-Lesions lesion features and reader weights
    step lw_features analysis/rq4_lesion_weights.py features --procs $P
    step lw_check analysis/rq4_lesion_weights.py check_order --procs $P
    step lw_analyze analysis/rq4_lesion_weights.py analyze --procs $P
}
deploy() {           # DDR lesions and duplicate groups, deployment rules, lesion criteria of each rater
    recalibration; data_lesions
    step ddr_lesions analysis/rq3_ddr_lesions.py run --procs $P
    step deploy_refit analysis/rq1_deploy_rules.py refit --procs $P
    step deploy_task1 analysis/rq1_deploy_rules.py task1 --procs $P
    step deploy_task2 analysis/rq1_deploy_rules.py task2 --procs $P
    step deploy_task4 analysis/rq1_deploy_rules.py task4 --procs $P
    step lesion_criteria analysis/rq4_lesion_criteria.py run --procs $P
}
reference_standard() {
    deploy; lesion_features
    step reader_grm analysis/rq4_reader_grm.py run --procs $P
    step refstd_ratio analysis/rq4_refstd_ratio.py run --procs $P
    step reader_rater3 analysis/rq4_reader_as_rater.py task3
    step reader_rater4 analysis/rq4_reader_as_rater.py task4
    step refstd_ratio_ret analysis/rq4_refstd_ratio.py run_retfound
    step refstd_r50 analysis/rq4_refstd_ratio_resnet50.py run
}
public_sites() {     # recalibration, lesion tracking, precheck at the public sites, every backbone
    reference_standard
    local D=analysis/run_public_sites.py
    step pub_recal_run $D rq1_recal_run run --procs $P
    step pub_recal_check $D rq1_recal_run check --procs $P
    step pub_recal_boot $D rq1_recal_boot run --procs $P
    step pub_tracking $D rq4_lesion_tracking run
    step pub_distance $D rq4_lesion_distance run --procs $P
    step pub_precheck $D rq1_precheck run --procs $P
    step pub_tidy $D robust_tidy run
}
public_sites_v1() {  # the same for ResNet-50 / ViT-B/16 only (the seed comparison reads it)
    reference_standard
    step v1_recal_run analysis/rq1_recal_run.py run --procs $P
    step v1_recal_check analysis/rq1_recal_run.py check --procs $P
    step v1_recal_boot analysis/rq1_recal_boot.py run --procs $P
    step v1_tracking analysis/rq4_lesion_tracking.py run
    step v1_distance analysis/rq4_lesion_distance.py run --procs $P
    step v1_precheck analysis/rq1_precheck.py run --procs $P
    step v1_tidy analysis/robust_tidy_resnet50_vit.py run
}
nmc() {
    data_nmc
    step nmc_q1 analysis/rq3_nmc.py q1 --procs $P
    step nmc_q3 analysis/rq3_nmc.py q3 --procs $P
}
step1() {            # Step 1 diagnosis, last-layer retraining, locked-rule correction
    public_sites; nmc
    step diag analysis/step1_diagnosis.py run --procs $P
    step lastlayer_pilot analysis/rq1_lastlayer_pilot.py run --procs $P
    step lastlayer analysis/rq1_lastlayer.py run --procs $P
    step fix_locked analysis/step1_fix_locked.py --procs $P
}
finetune() {         # full fine-tuning: units (before training), analysis (after scripts/train_all.sh finetune)
    step1
    step ft_units analysis/rq1_finetune_units.py
    [ -n "$(ls "$DR_OUT/results/finetune/scores" 2>/dev/null)" ] || { echo "fine-tuning scores missing: run scripts/train_all.sh finetune"; exit 1; }
    step ft_analyze analysis/rq1_finetune.py --procs 20
}
seeds() {            # seeds 43 / 44
    public_sites_v1; nmc; step1
    for s in 43 44; do
        step s${s}_recal_run analysis/robust_seeds_public.py $s rq1_recal_run run --procs $P
        step s${s}_recal_boot analysis/robust_seeds_public.py $s rq1_recal_boot run --procs $P
        step s${s}_distance analysis/robust_seeds_public.py $s rq4_lesion_distance run --procs $P
        step s${s}_precheck analysis/robust_seeds_public.py $s rq1_precheck run --procs $P
        step s${s}_refstd analysis/robust_seeds.py refstd $s
        step s${s}_nmc_q1 analysis/robust_seeds.py nmc $s q1
        step s${s}_nmc_q3 analysis/robust_seeds.py nmc $s q3
        step s${s}_diag analysis/robust_seeds.py diag $s
    done
    step seeds_collect analysis/robust_seeds.py collect
}
examples() {
    finetune
    step examples analysis/rq3_image_examples.py
    step examples_export analysis/rq3_image_examples_export.py
}
review() {           # target attainment, label amounts, DDR split, tables, further checks, recalibrate-then-check, random samples
    finetune; seeds
    step attain analysis/rq1_target_attainment.py run --procs $P
    step label_budget analysis/rq2_label_budget.py run --procs $P
    step ddr_split analysis/robust_ddr_split.py run --procs 8
    step tables analysis/paper_tables.py run
    step retrain_amount analysis/rq1_retraining_amount.py run --procs $P
    step checks analysis/additional_checks.py run --procs $P
    step review_checks analysis/review_checks.py run --procs $P
    step ddr_finetune_profile analysis/rq3_ddr_finetune_profile.py run --procs 35
    step rule_check analysis/step1_rule_check.py
    step reach_vs_recal analysis/rq2_reach_vs_recal.py run --procs $P
    step unstratified analysis/rq2_unstratified.py run --procs $P
}
figure() {  # figure <script> <out.pdf> [args]
    local s=$1 o=$2; shift 2
    mkdir -p "$(dirname "$o")"
    "$PYTHON" "figures/$s" "$@" "$o" && echo "  -> $o"
}
FIGS=${FIG_DIR:-$DR_OUT/figures}
PV=$DR_OUT/figures/print_values
print_values() {  # the values of the print-size figures (figures/print/), from the result files present
    "$PYTHON" figures/print/build_values.py "$PV"
}
