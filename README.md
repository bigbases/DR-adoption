# Adopting an external DR grading model at a new site: code

Code for every number in the paper: training the external GDRNet models, per-image outputs at the
GDRBench sites, DDR and the hospital (NMC) site, and the analyses behind each table and figure.

The code is organised by experiment (`experiments/E<nn>_<name>/`), in the order the experiments were run.
Each analysis was pre-registered before its results were seen. The plans are in `preregistration/`, and every
analysis script checks the sha256 of its plan before running.

```
DGDR/                       GDRNet authors' code (github.com/chehx/DGDR @ 10f3397) with local additions
                            (docs/DGDR_local_changes.patch); the paper uses only --algorithm GDRNet
common/                     GDRBench unpacking, FOV masks, Retinal-Lesions setup
figures/                    plotting scripts of the paper figures (section 6)
training/train_gdrnet_resnet50.sh   main-configuration models (ResNet-50, seed 42): lodo-<site> x 6, all6
experiments/E01, E09        per-image outputs of those models (GDRBench sites)
experiments/E06             single-source models (ResNet-50 / ViT-B/16 / RETFound; cross-entropy and CORAL heads)
experiments/E10, E13        Retinal-Lesions lesion features; links of DDR / IDRiD lesion releases to GDRBench images
experiments/E11             calibration-benchmark splits and k-shot draws reused by later experiments
experiments/E14             ViT-B/16 and RETFound GDRNet models; per-image outputs of every model (incl. DDR)
experiments/E15-E32         analyses (E29-E32 scripts are in E28_review/); see section 6
preregistration/<exp>/      frozen analysis plans (README_prereg_frozen.md) and their records
figures/                    the paper figures drawn from analysis outputs (Matplotlib)
docs/DGDR_local_changes.patch   diff of DGDR/ against the upstream commit
```

## 1. Environment

```bash
pip install -r requirements.txt     # Python 3.10, torch 2.9.1, torchvision 0.24.1, CUDA 12.8
```

Training and inference use one GPU (`CUDA_VISIBLE_DEVICES=<id>`; the scripts stop if it is unset).
Analyses run on CPU only. They stop unless `CUDA_VISIBLE_DEVICES` is empty, and they are run with one thread:

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 2. Paths

All commands are run from the repository root.

| Location | Contents | Set by |
|---|---|---|
| `./datasets/` | GDRBench images, masks and splits; Retinal-Lesions release | fixed (symlink it if the data live elsewhere) |
| `$DR_OUT` (default `./outputs`) | `runs/` (model weights and logs), `analyses/<exp>/` (per-image outputs, results, reports), private NMC data | environment variable `DR_OUT` |

Before running analyses, copy the plans next to the results they govern:

```bash
mkdir -p "$DR_OUT/analyses" && cp -r preregistration/* "$DR_OUT/analyses/"
```

Per-image output files store absolute image paths. The code reads them relative to `.../GDRBench/images/`,
so outputs written on one machine can be analysed on another.

## 3. Data

**GDRBench (APTOS, DeepDR, FGADR, IDRiD, Messidor-2, Retinal-Lesions, DDR).** Obtain the preprocessed images
as described in `DGDR/GDRBench/README.md`, put the archive at `datasets/gdrbench_images.zip`, then

```bash
bash common/prepare_data.sh          # unpack, link datasets/GDRBench/{images,splits}, build FOV masks
```

The splits are those of the GDRNet authors (`DGDR/GDRBench/splits/`).

**Retinal-Lesions release** (lesion masks, and the EyePACS grades of the same images used in the reference-standard
analysis). Unpack `retinal-lesions-v20191227` into
`datasets/_downloads/retinal_lesions_raw/retinal-lesions-v20191227/`.

**NMC (hospital site).** Not public (see the paper's data availability statement). The code expects, under
`$DR_OUT/NMC_anonymised/`: `images/` (original fundus photographs), `final_label.csv` (lesion codes per image),
`nmc_label/` (the text labels, used only for comparison) and `corrupt_files.txt` (names of files that fail a
full JPEG decode, one per line). `experiments/E21_nmc/` derives everything else (anonymous serials, stages,
exclusions, splits, GDRBench-format images). No original file name or hospital pseudonym is written to any result.

## 4. Training and per-image outputs

```bash
GPU=0 bash training/train_gdrnet_resnet50.sh                         # ResNet-50, seed 42: lodo-<site> x 6, all6
GPU=0 bash experiments/E26_seed/run_train.sh                         # ResNet-50, seeds 43 and 44 (+ their outputs)
GPU=0 bash experiments/E14_backbone_ext/run_all.sh                   # ViT-B/16 / RETFound GDRNet + outputs, DDR inference
CUDA_VISIBLE_DEVICES=0 bash experiments/E06_single_source_ordinal/run_ce_single_source_all.sh   # single-source models
CUDA_VISIBLE_DEVICES=0 bash experiments/E06_single_source_ordinal/run_coral_single_source_all.sh  # single-source, CORAL head
```

`lodo-<site>` is trained on the other five GDRBench sites (`<site>` held out), and `all6` on all six. All runs use
`DGDR/main.py --algorithm GDRNet --dg_mode DG --num_classes 5 --val_ep 10`, 100 epochs, with the last-epoch
weights (`<run>/last/`). The arguments are those in the `log.txt` of the original runs.

Per-image outputs (logits, probabilities, expected grade, features) of the ResNet-50 seed-42 models on the
GDRBench sites go to the E01 / E09 locations that the analyses read. `E14/run_all.sh` writes those of the ViT-B/16
and RETFound models and the DDR outputs of every model to `$DR_OUT/analyses/E14/outputs/<run>/<SITE>.npz`,
and `E26_seed/run_train.sh` those of seeds 43 / 44. NMC is prepared and inferred by E21:

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/E01_dg_baselines/prep_gdrnet_lodo_target_outputs.py   # lodo-<site> on its held-out site
CUDA_VISIBLE_DEVICES=0 python experiments/E09_multidomain/prep_per_domain_boundary_outputs.py   # all6 on the six sites
python experiments/E21_nmc/labels.py     # NMC label cleaning, stages, exclusions
python experiments/E21_nmc/splits.py     # 20 patient-level adjustment / evaluation splits
python experiments/E21_nmc/prep.py       # GDRBench-format NMC images (date stamp and corner mark removed)
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python experiments/E21_nmc/infer_nmc.py run             # every model on NMC
```

`infer_outputs.py` checks its argmax against the epoch-100 confusion matrices in each run's `log.txt`.

Last-layer retraining is computed inside the analyses (`E23_lastlayer`, `E24_lastlayer_all`). Full fine-tuning is
`experiments/E25_finetune/e25_units.py`, then `CUDA_VISIBLE_DEVICES=0 python experiments/E25_finetune/e25_train.py run`,
then `e25_analyze.py`.

## 5. Analyses

Run in this order (CPU, settings of section 1). Every script writes `$DR_OUT/analyses/<exp>/` with a `report.md`
and checks its pre-registered plan first. `synthetic` subcommands, where present, run the full analysis on random
scores and are only code checks.

| Step | Command |
|---|---|
| Lesion data linking (DDR / IDRiD official releases) | `python experiments/E13_lesion_data/match_lesion_data.py idrid`, then `... ddr` |
| Retinal-Lesions lesion features and E10 scores | `python experiments/E10_criteria_shift/analyze_lesion_prep.py`, `python experiments/E10_criteria_shift/analyze_criteria_shift.py` |
| Calibration splits and k-shot draws | `experiments/E11_calibration_benchmark/analyze_calibration_benchmark.py`, `..._weighted.py` |
| E15 per-image re-run and lesion features | `python experiments/E15_rerun_lesion/rerun_e11_per_image.py all`; `lesion_feature_analysis.py features`, `check_order`, `analyze` |
| E16 DDR lesions and duplicate groups | `python experiments/E16_deploy_lesion/ddr_lesion.py run` |
| E17 reference standards | `grm_readers.py run`; `boundary_shift.py run` and `run_retfound`; `reader_and_e15.py task3` |
| E18 / E19 public-site analyses | `python experiments/E19_retfound/e19.py <module> run` for `calib_run`, `task1_boot`, `tracking`, `distance`, `precheck`, `robustness_tidy_e19`, in this order; `reproduce_e18.py` |
| E20 ResNet-50 reference-standard check | `python experiments/E20_resnet50_s2/e17_task2_resnet50_s2.py run` |
| E21 NMC | `python experiments/E21_nmc/s2_data.py`; `s2_analysis.py q1`, `s2_analysis.py q3` |
| E22 Step 1 diagnosis | `python experiments/E22_diag/diag.py run`, then `fix_locked_20261013.py` (writes `E22/correction_20261013/`, used by everything downstream) |
| E23 / E24 last-layer retraining | `python experiments/E23_lastlayer/lastlayer.py run`; `python experiments/E24_lastlayer_all/lastlayer_all.py run` |
| E25 full fine-tuning | `e25_units.py`; `e25_train.py run` (GPU); `e25_analyze.py` |
| E26 seeds 43 / 44 | `bash experiments/E26_seed/run_analysis.sh` |
| E27 image examples | `python experiments/E27_figures/e27_figures.py`; `e27_export.py` |
| E28-E32 | `python experiments/E28_review/<script>.py run` for `e28_thresholds`, `e29_task1`, `e29_task2`, `e30_ddr_split`, `e31_tables`, `e32_reanalysis` |

`--procs N` (where accepted) sets the number of worker processes for the bootstrap.

## 6. Reproducing the tables and figures

Files are under `$DR_OUT/analyses/`. Tables and figures are named by the beginning of their caption.

Figure scripts are in `figures/` and read `$DR_OUT/analyses/` (or `DR_ANALYSES`). The scripts
`make_fig_ordering_branch`, `make_fig_lesion_profile_audit`, `make_fig_reference_standards`, `make_fig_lesion_weights`
and `make_fig_image_examples` use the Inter font: `figstyle.setup_inter()` takes it from `DR_FONT_DIR` or a TeX Live
install and stops if it is missing.

| Paper (caption) | Script | Numbers in |
|---|---|---|
| Fig. *Step 1 diagnosis at every site and in every configuration* | E22, E26; `python figures/make_fig_overview.py out.pdf` | `E22/correction_20261013/diag_site_corrected.csv` (resnet50, vit, retfound), `E26/e22_s43/diag_site.csv`, `E26/e22_s44/diag_site.csv`: rows `metric=spec_at_sens85`, `level=group`, `head=ce`; `score` E / P2 = panels (a) / (b) |
| Table *Step 1 diagnosis* | `e31_tables.py run` | `E31/e31_table3.csv`; † from `E31/e31_boundary_seeds.csv` |
| Fig. *Score distributions and referral ROC curves* | `python experiments/E28_review/fig2_dump_server.py fig.json`; `python figures/make_fig2_site_cases.py fig.json out.pdf` | the json (NMC model chosen by the E27 median rule) |
| Table *Threshold-problem branch actions* | E19, E28, E21 | locked and T0: `E19/task6/fig6_referral.csv`; T0 / T1 success: `E28/e28_results.csv` (cell main, k20); ΔbAcc: `E19/task6/table1.csv` (M2, k20, `d_bacc`); NMC: `E21/stage2/nmc_q3.csv` (set main, group, k20) |
| Fig. *Spec85 before and after local retraining* | E25 (`e25_analyze.py`); `python figures/make_fig_ordering_branch.py out.pdf` | `E25/finetune_results.csv` (metric spec85; methods locked / lastlayer_E24 / finetune_random; DDR and NMC multi-source = group rows) |
| Fig. *Labelled images needed for the Step 1 diagnosis* | `e29_task1.py run`, `e32_reanalysis.py run`; `python figures/make_fig_labels.py out.pdf` | `E29/e29_task1_curve.csv`, `E32/e32_r6_halfagree.csv` |
| Fig. *Referral rate by lesion profile* | E25 (`e25_analyze.py`); `python figures/make_fig_lesion_profile_audit.py out.pdf` | `E25/finetune_lesion_profile.csv`; profile sizes (fewer than 20 images not shown) from `E25/units/*__u0.npz` |
| Fig. *Grades of two reader groups* | `grm_readers.py run` (E17); `python figures/make_fig_reference_standards.py out.pdf` | (a) `E17/task1/table_CxE.csv`; (b) `E17/task1/delta_tau.csv` (logistic, H1eq), bands `E17/task1/profile_ratio.csv` (logistic, ratio 0.25-4) |
| Table *Magnitude of the reference-standard difference* | E20, E17, E26 | (a) `R.csv` rows S2 lodo-RLDR, M2, variant main: `E17/task2/resnet50_s2/R.csv` (ResNet-50), `E17/task2/R.csv` (ViT-B/16), `E17/task2/retfound/R.csv`, `E26/e17_s43/R.csv`, `E26/e17_s44/R.csv`; (b) `E17/task3/reader_as_judge.csv` |
| Supp. Table *Agreement between the Step 1 diagnoses on the two disjoint halves* | `e32_reanalysis.py run` | `E32/e32_r6_halfagree.csv` |
| Supp. Fig. *Weights placed on lesions* | E15 (`lesion_feature_analysis.py`), E19; `python figures/make_fig_lesion_weights.py out.pdf` | (a) `E15/task2/reader_coefs.csv` (gt0); (b) `E19/task6/fig2_tracking.csv` (gt0, ResNet-50 CE: S2 lodo-RLDR model rows, S1 cell rows of the four single-source models) |
| Supp. Fig. *Image examples from the lesion-profile audit* | E27 (`e27_figures.py`, `e27_export.py`); `python figures/make_fig_image_examples.py out.pdf` | `E27/export/selected_examples.csv` and `E27/export/examples/` (NMC images exist only where the NMC data are); circles from the Retinal-Lesions masks |
| Supp. Table *Diagnoses and results of the branch tests by backbone and training seed* | E22, E26, E31, E19, E28, E24 | diagnoses as in the overview figure; recalibration gain `E19/task6/table1.csv`, `E26/seed_conclusions.csv`; target attainment `E28/e28_results.csv` (T0, k20); ordering branch `E24/verdict_summary.csv`, `E24/lastlayer_all_sites.csv` |
| Supp. Table *Summary of diagnoses and experimental checks by site* | compiled from the files above | plus `E30` (DDR split) |

Numbers that appear only in the text: out-of-sample check of Spec85 `E32/e32_r5_oos.csv`; Step 1 with EyePACS
grades `E32/e32_s17_rl_refstd.csv`; EyePACS referral rates by lesion profile `E31/e31_rl_audit.csv`;
retraining data-amount curve `E29/e29_task2_curve.csv`; DDR split `E30/`.

## 7. Notes

- **Locked-rule correction.** The first E22 run and the E24 locked rows used one image's prediction for every image
  (`pred_M0` row 0). `experiments/E22_diag/fix_locked_20261013.py` recomputes them; all later analyses, tables and
  figures read `E22/correction_20261013/` and `E24/correction_20261013/`.
- **NMC.** Images are referred to by anonymous serials (`I#####`, patients `P#####`) assigned from the sorted original
  names; the mapping is recomputed from the originals and never stored in results. `E27/e27_export.py` writes the
  serial-to-file map only to `$DR_OUT/NMC_private/`.
- **DGDR.** `docs/DGDR_local_changes.patch` is the diff against upstream commit 10f3397. For the models in the paper
  the changes are: `--output` is used as given; `--save_ckpt` writes the best-validation weights and also the
  last-epoch weights to `<run>/last/`, which every analysis uses; the final test pass on the best-validation model is
  dropped, so the logged test metric is the last-epoch one. The other additions are algorithms that were explored and
  are not used in the paper (`--algorithm GDRNet` only).
- **Raw lesion releases** for E13 / E16 (official DDR with lesion segmentations, IDRiD) are read from
  `$DR_OUT/datasets_raw/{DDR_raw,IDRiD,IDRiD_raw}`.
