#!/usr/bin/env bash
# Fig. 2 "Step 1 diagnosis by site"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
step1; nmc; seeds; print_values
"$PYTHON" figures/print/make_fig_diagnosis_by_site.py "$PV" "$FIGS"
