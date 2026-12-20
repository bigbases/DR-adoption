#!/usr/bin/env bash
# Every analysis behind the paper (CPU), then every figure. Steps already done are skipped.
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
review; examples; reference_standard; lesion_features
for s in scripts/reproduce_fig_*.sh; do bash "$s"; done
