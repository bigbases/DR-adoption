#!/usr/bin/env bash
# Fig. 5 "Labelled images needed for the Step 1 diagnosis" (and Supp. Tables 3 and 4)
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
review; print_values
"$PYTHON" figures/print/make_figs.py "$PV" "$FIGS" fig5
echo "numbers: label_amount/task1_curve.csv, unstratified_sampling/unstratified_sampling.csv, additional_checks/r6_halfagree.csv"
