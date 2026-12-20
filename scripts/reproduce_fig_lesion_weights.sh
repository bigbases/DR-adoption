#!/usr/bin/env bash
# Supp. Fig. 3 "Weights placed on lesions"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
lesion_features; public_sites; print_values
"$PYTHON" figures/print/make_figs.py "$PV" "$FIGS" supp_fig3
