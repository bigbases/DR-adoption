#!/usr/bin/env bash
# Fig. 4 "Spec85 before and after retraining on 795 local images"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
finetune; print_values
"$PYTHON" figures/print/make_figs.py "$PV" "$FIGS" fig4
