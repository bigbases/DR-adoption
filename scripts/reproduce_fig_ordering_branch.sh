#!/usr/bin/env bash
# Fig. "Spec85 before and after local retraining"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
finetune
figure make_fig_ordering_branch.py "$FIGS/fig_ordering_branch.pdf"
