#!/usr/bin/env bash
# Table "Step 1 diagnosis" (and Supp. Table "Diagnoses and results of the branch tests by backbone and training seed")
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
review
echo "numbers: $DR_OUT/results/tables/table3.csv, boundary_seeds.csv"
