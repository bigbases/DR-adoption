# E15_rerun_lesion

**Question.** (1) Rerun the E11 calibration benchmark (M0-M5) and its weighted add-on (M4b, M5b) exactly,
now saving per-image outputs, and add image-level bootstrap CIs. (2) On Retinal-Lesions (= GDRBench RLDR),
which lesion features (presence / count / area) do the two readers (45-expert consensus, EyePACS) weight,
and which do the models' scores follow at a fixed grade?
CPU only, torch threads 1, no training, no new inference.

**Used in.** (not yet). Report: `$DR_OUT/analyses/E15/report.md` (Korean)

## Scripts

| Script | What |
|---|---|
| `rerun_e11_per_image.py` | (new, 2026-09-30) Task 1. Imports E11 `analyze_calibration_benchmark.py` / `_weighted.py` unchanged (both prereg sha256 checked). Stages `run` (per-image npz per job + `per_target.json`), `check` (vs E11 `benchmark/` and `weighted/per_target.json`), `boot` (2,000 image-level multinomial resamples, percentile 95% CI; method - M0 differences from the same resamples; fitted boundaries/heads held fixed). |
| `config_e11_models.json` | Job list. Default reproduces E11's 192 jobs (asserted). `domains` order fixes seeds: append DDR at the end, never reorder. E14 models: add an `e14_outputs` entry (example in `_example_not_run`). |
| `lesion_feature_analysis.py` | (new, 2026-09-30) Task 2. Stages `features`, `check_order`, `analyze` (run once; lock file `analyze_ran.json`). Pre-registration `$DR_OUT/analyses/E15/task2/README_prereg_frozen.md` (sha256 asserted). numpy/scipy only (statsmodels not installed): cumulative-logit by BFGS with analytic gradient, OLS by lstsq. |

Task 2 definitions (full text in the frozen prereg): FOV = grey > 15, largest 8-cc, holes filled;
per type `pres`, `cnt` = log1p(8-cc count), `area` = log1p(per mille of FOV); main `gt0` (mask > 0),
sensitivity `v255` (mask == 255 only) and `ws` (EDT h-maxima watershed count, h = 1 px);
types with < 20 present images dropped (PRH, VH). 2-1 readers: steps 1/2/3, LR + AIC, stacked
consensus/EyePACS model with source interactions (cluster bootstrap). 2-2 models (31): standardized score ~
step features + grade fixed effects (consensus, then EyePACS). 2-3 rank table.

**Post-hoc amendment (before `analyze`).** The CORAL order check (prereg: max |s - s_E10| < 1e-3) failed for
ViT/RETFound by a per-model constant (E10 recovered s with a lstsq intercept); the check now uses the
constant-removed difference < 1e-3 plus rank equality. Recorded in `manifest.json` (`amendment_post_hoc`).

## Results

- `$DR_OUT/analyses/E15/task1/`
  - `per_image/<setting>__<bb>__<head>__<source>__<target>.npz`: y, logits, E, probs, split/shot indices,
    predictions of every method for every split x label set, M5/M5b probabilities
  - `per_target.json`, `reproduce_*.csv/json`, `boot/*.npz`, `ci_per_target.csv`, `ci_per_cell.csv`, manifests
- `$DR_OUT/analyses/E15/task2/`
  - `features.csv`, `features_qa.json`, `check_coral_order.csv`
  - `reader_steps.csv`, `reader_coefs.csv`, `stacked.csv`, `corr.csv`, `vif.csv`
  - `model_steps.csv`, `model_coefs.csv`, `model_summary.csv`, `models.csv`, `rank_table_gt0.csv`
  - `sensitivity_verdict_changes.csv`, `ws_vs_cc_counts.csv`, `manifest.json`
- Registry: `registry/analyses.csv` (`20260930_E15_rerun_lesion`)

```
E="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
$E python experiments/E15_rerun_lesion/rerun_e11_per_image.py run --procs 40
$E python experiments/E15_rerun_lesion/rerun_e11_per_image.py check
$E python experiments/E15_rerun_lesion/rerun_e11_per_image.py boot --procs 40
$E python experiments/E15_rerun_lesion/lesion_feature_analysis.py features --procs 16
$E python experiments/E15_rerun_lesion/lesion_feature_analysis.py check_order
$E python experiments/E15_rerun_lesion/lesion_feature_analysis.py analyze --procs 16   # once
```
