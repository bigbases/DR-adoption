#!/usr/bin/env bash
# Supp. Fig. 4 "Step 1 diagnosis with intervals in every configuration and on both scores"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
step1; seeds
figure make_fig_overview.py "$FIGS/fig_step1_overview.pdf"
