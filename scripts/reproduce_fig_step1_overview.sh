#!/usr/bin/env bash
# Fig. "Step 1 diagnosis at every site and in every configuration"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
step1; seeds
figure make_fig_overview.py "$FIGS/fig_step1_overview.pdf"
