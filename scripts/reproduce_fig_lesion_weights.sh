#!/usr/bin/env bash
# Supp. Fig. "Weights placed on lesions"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
lesion_features; public_sites
figure make_fig_lesion_weights.py "$FIGS/fig_lesion_weights.pdf"
