#!/usr/bin/env bash
# Table "Threshold-problem branch actions"
source "$(dirname "${BASH_SOURCE[0]}")/pipeline.sh"
public_sites; nmc; review
echo "numbers: public_sites/task6/fig6_referral.csv, public_sites/task6/table1.csv, target_attainment/results.csv, nmc/stage2/nmc_q3.csv"
