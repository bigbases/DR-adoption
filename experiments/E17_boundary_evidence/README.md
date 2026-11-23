# E17_boundary_evidence

**Question.** On Retinal-Lesions, are the grade boundaries of the 45-expert consensus (C = GDRBench RLDR label)
and of the EyePACS (Kaggle) grade (E) different beyond noise, and how large is that label-only boundary shift
next to the boundary shift between sites seen by models not trained on RLDR? Plus: E as a judge of C
(referral sens/spec, 5-grade bAcc), and the E15 / E16 numbers for S2 ResNet-50 CE lodo-RLDR side by side.
CPU only, torch/BLAS threads 1, no training, no inference; reads saved files only.

**Used in.** E17 report only (not yet in the paper). Report: `$DR_OUT/analyses/E17/report.md` (Korean)

Pre-registration: `$DR_OUT/analyses/E17/README_prereg_frozen.md` + `README_prereg_amendment1.md`
(quadrature / a-range change made after the synthetic test, before any real-data fit). Both sha256 values are asserted by
every script; save times are in `prereg_record.json`. Each task runs once (lock `<task folder>/ran.json`). Test runs
use random data only, written to a scratch folder and discarded (`synthetic` stages).

## Scripts

| Script | What |
|---|---|
| `e17_common.py` | Prereg / lock / env checks, RLDR C and E grades (asserts C == GDRBench RLDR label), IDRiD exclusion list (E16 task 5, exact relative-path match), expected grade E[y], estimability rule (both grades >= 5 images). |
| `grm_readers.py` | Task 1. 2-rater graded response model, marginal ML on the 5x5 table (1,601-point grid on [-8, 8]), logistic main / probit sensitivity; H1, H0, H0_k, H1eq/H0eq; LR / AIC; profile over a_E/a_C (identification); bootstrap 2,000 (Δτ, a_E/a_C, expected-grade curves); one-off comparison with girth 0.8.0 `grm_mml` (unpacked wheel in a scratch folder, `--girth_dir`). |
| `boundary_shift.py` | Task 2. Δ_ref (E vs C boundaries on the same RLDR scores), Δ_site (unseen target vs source held-out crossval), R_k and R with separate resampling of RLDR / each target / source set; M2 main, M3 variant; FGADR-target-excluded sensitivity. Stage `run_retfound` adds the E14 RETFound lodo-RLDR model once E14 has written its outputs. |
| `reader_and_e15.py` | Task 3 (E judge of C and reverse), task 4 (reads E15 `ci_per_target.csv` and E16 task 3 `per_job.csv`), `eta` (E14 remaining time from run logs). |

## Results

`$DR_OUT/analyses/E17/`
- `task1/` `table_CxE.csv`, `agreement.csv`, `fits.csv`, `tests.csv`, `delta_tau.csv`, `curves.csv`, `profile_ratio.csv`,
  `identification.json`, `girth_check.json`, `quadrature_check.json`, `boot_params.npz`
- `task2/` `source_split_used.csv`, `boundaries.csv`, `delta_ref.csv`, `delta_site.csv`, `R.csv`, `summary_cells.csv`,
  `notes.csv`, `boot.npz`; `task2/retfound/` same files for the RETFound GDRNet model
- `task3/reader_as_judge.csv`, `task4/e15_e16_side_by_side.csv`, `eta_<time>.json`
- each task folder: `manifest.json` (start / end, prereg sha256), `ran.json` (lock)
- Registry: `registry/analyses.csv` (`20261001_E17_boundary_evidence`)

```
E="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
cd experiments/E17_boundary_evidence
$E python grm_readers.py run --procs 36 --girth_dir <scratch>/girth_pkg   # girth-0.8.0 wheel from PyPI, unzipped
$E python boundary_shift.py run --procs 10
$E python boundary_shift.py run_retfound            # after E14 RETFound lodo-RLDR outputs exist
$E python reader_and_e15.py task3
$E python reader_and_e15.py task4
$E python reader_and_e15.py eta
# tests (random data, scratch folder, discarded):
$E python grm_readers.py synthetic --out <scratch>/syn1 --n_boot 72 --girth_dir <scratch>/girth_pkg
$E python boundary_shift.py synthetic --out <scratch>/syn2 --n_boot 50
$E python reader_and_e15.py synthetic --out <scratch>/syn3
```
