#!/usr/bin/env bash
# Fig. "Labelled images needed for the Step 1 diagnosis" (and Supp. Table "Agreement between the Step 1 diagnoses on the two disjoint halves")
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
review
figure make_fig_label_budget.py "$FIGS/fig_label_budget.pdf"
