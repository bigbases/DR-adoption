#!/usr/bin/env bash
# Fig. 6 "Referral rate of the external model by lesion profile" and Supp. Fig. 2 (after retraining)
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
finetune; print_values
"$PYTHON" figures/print/make_fig_lesion_profile.py "$PV/fig6_lesion_profile.csv" "$FIGS/fig6.pdf" "$FIGS/supp_fig2.pdf"
