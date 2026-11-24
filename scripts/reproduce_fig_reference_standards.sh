#!/usr/bin/env bash
# Fig. "Grades of two reader groups for the same images" and Table "Magnitude of the reference-standard difference"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
reference_standard; seeds
figure make_fig_reference_standards.py "$FIGS/fig_reference_standards.pdf"
echo "table numbers: reference_standard/task2/{resnet50_s2,.,retfound}/R.csv, seeds/refstd_s4{3,4}/R.csv, reference_standard/task3/reader_as_judge.csv"
