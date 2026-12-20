#!/usr/bin/env bash
# Supp. Fig. 1 "Image examples from the lesion-profile audit" (NMC images only where the NMC data are)
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
examples
figure make_fig_image_examples.py "$FIGS/fig_image_examples.pdf"
