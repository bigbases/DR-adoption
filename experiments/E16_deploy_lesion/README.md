# E16_deploy_lesion

**Question.** From the adopting institution's side: (1) how many labels a site needs before referral reaches
sens > 0.85 and spec > 0.825 (Abràmoff 2018 targets), (2) whether calibration adds net benefit over the
uncalibrated P(≥2) (decision curves), (3) on Retinal-Lesions, whether calibration moves a model's lesion
criteria toward the institution's (45-expert consensus) label, (4) whether head retraining (M5/M5b) changes
the order of the scores or only the boundaries, (5) DDR lesion data prepared and checked for later use.
CPU only, torch/BLAS threads 1, no training, no inference; reads the saved E15 per-image files.

**Used in.** (not yet; results reported in the E16 report only). Report: `$DR_OUT/analyses/E16/report.md` (Korean)

Pre-registration: `$DR_OUT/analyses/E16/README_prereg_frozen.md` (sha256 asserted by every script;
save time in `prereg_record.json`). Each task runs once (lock `<task folder>/ran.json`). Test runs use random
data only, written to a scratch folder and discarded (`synthetic_all` / `synthetic` stages).

## Scripts

| Script | What |
|---|---|
| `e16_common.py` | Shared: prereg / lock checks, job list from the E15 config, E15 bootstrap weights (`[20260930, set_code, dom_idx]`, 2,000), weighted AUC / Spearman vectorised over replicates, weighted cumulative logit of grade ~ one covariate (Newton, step halving, grad < 1e-6, replicate-vectorised), estimability rule. |
| `deploy_analysis.py` | Tasks 1, 2, 4. Stage `refit` recomputes the E11 M5/M5b head fits (unchanged `FCE.optimize_full_head`, `WT.fit_full_ce_w`, same inputs) to get labelled-image P(≥2) for thresholds T5/T5b and stops unless the evaluation probabilities are bit-identical to the stored E15 `prob_M5`/`prob_M5b`. Stages `task1`, `task2`, `task4`. |
| `lesion_criteria.py` | Task 3. Axis L = stacked (consensus + EyePACS) cumulative logit of the 18 E15 gt0 features (unchanged E15 `ord_fit`); per judge boundary positions, d_k, D, ΔD with refit bootstrap. |
| `ddr_lesion.py` | Task 5. Processing rules and DDR split file from the E13 tables, IDRiD exclusion list, lesion features (FOV as E15), count check vs detection xml boxes, reader-side cumulative logit (E15 `ord_fit` with its module `K` set to 4 in-process). |

Extending: models / targets come from the E15 config (`--config`, same format as
`experiments/E15_rerun_lesion/config_e11_models.json`; E14 models via an `e14_outputs` entry, DDR by
appending to `domains`), with per-image files made by the E15 `rerun_e11_per_image.py run` (`--per_image`).
Task 3 uses every job in the config whose target is RLDR.

## Results

`$DR_OUT/analyses/E16/`
- `cache/` M5/M5b labelled-image P(≥2) per CE job + `refit_manifest.json`
- `task1/` `per_target.csv`, `per_cell.csv`, `required_labels_per_target.csv`, `required_labels_per_cell.csv`
- `task2/` `per_target.csv`, `per_cell.csv`, `curves_per_target.csv`, `curves_per_cell.csv`
- `task3/` `axis_L_coefs.csv` (+ sha in `axis_L.json`), `per_job.csv`, `per_cell.csv`, `institution_estimable.csv`
- `task4/` `per_target.csv`, `per_cell.csv`, `s3_negative_cases.csv`
- `task5/` `ddr_split.csv` (sha in `prep_summary.json`), `ddr_groups.csv`, `ddr_excluded.csv`, `idrid_exclusions.csv`,
  `features.csv`, `feature_distribution.csv`, `count_check*.csv`, `location_*.csv`, `reader_*.csv`,
  `sensitivity_verdict_changes.csv`, `side_by_side_retinal_lesions.csv`
- each task folder: `manifest.json` (start / end time, prereg sha256), `ran.json` (lock)
- Registry: `registry/analyses.csv` (`20260930_E16_deploy_lesion`)

```
E="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
$E python experiments/E16_deploy_lesion/deploy_analysis.py refit --procs 36
$E python experiments/E16_deploy_lesion/deploy_analysis.py task1 --procs 36
$E python experiments/E16_deploy_lesion/deploy_analysis.py task2 --procs 36
$E python experiments/E16_deploy_lesion/deploy_analysis.py task4 --procs 36
$E python experiments/E16_deploy_lesion/lesion_criteria.py run --procs 36
$E python experiments/E16_deploy_lesion/ddr_lesion.py run --procs 30
# tests (random data, scratch folder, discarded):
$E python experiments/E16_deploy_lesion/deploy_analysis.py synthetic_all --out <scratch>/syn1
$E python experiments/E16_deploy_lesion/lesion_criteria.py synthetic --out <scratch>/syn1
$E python experiments/E16_deploy_lesion/ddr_lesion.py synthetic --out <scratch>/syn5
```
