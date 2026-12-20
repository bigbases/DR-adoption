#!/usr/bin/env bash
# Fig. 3 "Score distributions and referral ROC curves"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
step1; nmc
"$PYTHON" figures/fig_site_cases_data.py "$DR_OUT/results/fig_site_cases.json"
figure make_fig_site_cases.py "$FIGS/fig_site_cases.pdf" "$DR_OUT/results/fig_site_cases.json"
