#!/usr/bin/env bash
# Fig. 7 "Grades of two reader groups" and Table 5 "Magnitude of the reference-standard difference"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
reference_standard; seeds; print_values
"$PYTHON" figures/print/make_figs.py "$PV" "$FIGS" fig7
echo "table numbers: reference_standard/task2/{resnet50_s2,.,retfound}/R.csv, seeds/refstd_s4{3,4}/R.csv, reference_standard/task3/reader_as_judge.csv"
