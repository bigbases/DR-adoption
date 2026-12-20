#!/usr/bin/env bash
# Supp. Table 5 "Step 1 diagnosis in the main configuration" and Supp. Table 6 "Results of the branch tests by backbone and training seed"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
review
echo "numbers: $DR_OUT/results/tables/table3.csv, boundary_seeds.csv"
