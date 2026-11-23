#!/bin/bash
# E26 task 3 (CPU): waits for run_train.sh (training + inference) to finish, then runs every analysis once per seed.
#   setsid nohup bash experiments/E26_seed/run_analysis.sh > ${DR_OUT}/analyses/E26/analysis_log.txt 2>&1 &
DR_OUT=${DR_OUT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/outputs}  # release: see README, Paths
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TL=${DR_OUT}/analyses/E26/train_log/driver.log
until grep -q "=== END" "$TL"; do sleep 300; done
grep -q "\[infer\] end rc=0" "$TL" || { echo "inference did not finish cleanly"; exit 1; }
E="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
W=experiments/E26_seed/e26_e18.py
O=experiments/E26_seed/e26_other.py
step(){ echo "=== $(date -Is) START $*"; $E python "$@" > /dev/null; echo "=== $(date -Is) END $*"; }
for seed in 43 44; do
    step $W $seed calib_run run --procs 40
    step $W $seed task1_boot run --procs 40
    step $W $seed distance run --procs 40
    step $W $seed precheck run --procs 40
    step $O e17 $seed
    step $O e21 $seed q1
    step $O e21 $seed q3
    step $O e22 $seed
done
step $O collect
echo ALL_DONE
