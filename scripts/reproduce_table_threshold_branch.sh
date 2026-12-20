#!/usr/bin/env bash
# Table 4 "Recalibration with 20 adjustment images per grade" (and Supp. Table 1)
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
public_sites; nmc; review
echo "numbers: public_sites/task6/fig6_referral.csv, public_sites/task6/table1.csv, target_attainment/results.csv, nmc/stage2/nmc_q3.csv, reach_vs_recal/reach_vs_recal.csv"
