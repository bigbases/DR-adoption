#!/usr/bin/env bash
# Fig. "Referral rate by lesion profile"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
finetune
figure make_fig_lesion_profile_audit.py "$FIGS/fig_lesion_profile_audit.pdf"
