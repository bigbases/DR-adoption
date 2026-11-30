# Pre-adoption assessment of deep learning models for diabetic retinopathy screening: can threshold recalibration meet the referral target under local grading?

Code of the paper. It contains the adoption decision procedure as a stand-alone tool for a receiving site
(section 1), and the code for every number in the paper: training the external GDRNet models, their per-image outputs at the
GDRBench sites, DDR and the hospital site (NMC), the Step 1 diagnosis, the branch tests of RQ1-RQ4, and the
tables and figures.

```
procedure/              the adoption decision procedure (Steps 1 and 2) for one site's CSV file; CPU, numpy only
examples/aptos/         worked example on a public dataset (APTOS)
tests/                  checks that procedure/ matches the analysis code
DGDR/                   not included: GDRNet authors' code (github.com/chehx/DGDR @ 10f3397) with local changes
                        (docs/DGDR_local_changes.patch), set up by scripts/setup_dgdr.sh; the paper uses only
                        --algorithm GDRNet
data_prep/              GDRBench images and masks, Retinal-Lesions, DDR / IDRiD lesion releases, NMC data
training/               every model and its per-image outputs (GPU)
analysis/               every analysis (CPU); the file name says which part of the paper it serves:
  step1_*                 Step 1 diagnosis
  rq1_*                   RQ1 branch actions: recalibration (recal_*, precheck, deploy_rules, target_attainment)
                          and retraining (lastlayer*, finetune*, retraining_amount)
  rq2_*                   RQ2 labelled images needed for the diagnosis
  rq3_*                   RQ3 lesion-profile audit (NMC, DDR lesions, image examples)
  rq4_*                   RQ4 reference standard (reader grades, lesion weights and tracking)
  robust_*                robustness: backbones, training seeds, DDR split
  run_public_sites.py     runs the public-site analyses for every backbone
  paper_tables.py, additional_checks.py
  lib_*.py, config_*.json shared code and model lists
figures/                plotting scripts
scripts/                train_all.sh (GPU), pipeline.sh, one reproduce_*.sh per table / figure
preregistration/        frozen analysis plans, one folder per results folder (sha256-checked)
docs/                   experiment_ids.md, translations.md, DGDR_local_changes.patch
```

## 1. The procedure at your site

`procedure/adoption_check.py` runs Step 1 (diagnosis) and Step 2 (lesion-profile audit) on the outputs of a received
model for a site's labelled images. It needs Python 3 and numpy only.

```bash
python procedure/adoption_check.py --input site.csv --out report/          # 2,000 bootstrap replicates
python procedure/adoption_check.py --input site.csv --out report/ --n-boot 2000 --seed 20261130 --min-profile 20
```

**Input.** A CSV file with one row per labelled image.

| Column | Required | Contents |
|---|---|---|
| `image_id` | yes | any identifier |
| `grade` | yes (or `referable`) | the site's reference grade, 0-4 on the international scale; referable = grade 2 or higher |
| `referable` | instead of `grade` | 0 / 1 |
| `p0` ... `p4` | yes | the received model's grade probabilities (softmax output); each row sums to 1 |
| `patient_id` | no | if given, the bootstrap resamples patients instead of images |
| `profile` | no | lesion profile of the image (e.g. `exudates only, no MA`); needed for Step 2 |

`procedure/from_npz.py <outputs.npz> <input.csv>` writes this file from a per-image output file of this repository
(keys `labels` and `probs` or `logits`).

**Output** (in `--out`).

| File | Contents |
|---|---|
| `report.md` | the report: Step 1 table, diagnosis, flags, indicated action; Step 2 table |
| `step1.json` | locked-rule sensitivity and specificity, Spec85 on s and on P(y>=2\|x), each with its estimate and 95% percentile interval; `diagnosis` (target met / threshold problem / ordering problem), `diagnosis_on_P`, `flags`, `stop_recalibration`, `action` |
| `step2.csv` | per profile and class (referable / non-referable): number of images, `reported` (at least `--min-profile` images), referral rate at a common specificity of 0.825 with its interval |

The definitions are those of the paper: target = sensitivity > 0.85 and specificity > 0.825 for referring grade 2 or
higher; locked rule = refer if the grade of maximum probability is 2 or higher; s = expected grade; Spec85(u) = the
highest specificity of a threshold on u that keeps sensitivity at 0.85 or higher. Flags mark a borderline diagnosis
(the Spec85 interval contains 0.825, or the diagnoses on s and P(y>=2|x) differ) and borderline target attainment
(Table *Decision rules of the procedure* of the paper). Step 2 sets the threshold on s at the weighted 0.825-quantile of the non-referable scores and
refers images above it.

**Checks.** `python tests/test_procedure.py` checks on synthetic data that Spec85 and the audit threshold equal
those of `analysis/step1_diagnosis.py` and `analysis/rq1_lastlayer_pilot.py`, and runs the tool end to end.

**Worked example (APTOS).** With the GDRBench images in place (section Data), `GPU=0 bash examples/aptos/run_example.sh`
(after `scripts/setup_dgdr.sh`) trains the external model of the paper for APTOS (GDRNet ResNet-50, seed 42,
trained on the other five GDRBench sites), writes its outputs on the APTOS images, converts them and runs the
procedure. The paper reports APTOS as a threshold problem for this model (Table *Step 1 diagnosis*). No model weights are
distributed; every model is retrained by the commands in section Training and per-image outputs.

## 2. Environment

```bash
pip install -r requirements.txt     # Python 3.10, torch 2.9.1, torchvision 0.24.1, CUDA 12.8
bash scripts/setup_dgdr.sh          # GDRNet authors' code at 10f3397 + local changes -> ./DGDR
```

The GDRNet code is not distributed here because its repository has no license; `scripts/setup_dgdr.sh` clones it
at the commit the paper used and applies `docs/DGDR_local_changes.patch`. Training and data preparation (GDRBench
splits, `rvsize.ipynb`) need it; `procedure/` and the analyses (`analysis/`, `figures/`) do not.

Training and inference use one GPU (`GPU=<id>`). Analyses run on CPU with one thread per process
(`scripts/pipeline.sh` sets `CUDA_VISIBLE_DEVICES=` and the thread variables, and every analysis stops
otherwise). The figures use the Inter font: `figures/figstyle.py` takes it from `DR_FONT_DIR` or a TeX Live
install.

## 3. Paths

All commands are run from the repository root.

| Location | Contents | Set by |
|---|---|---|
| `$DR_PROJ/datasets/` | GDRBench images, masks and splits; Retinal-Lesions release | `DR_PROJ` (default: the repository) |
| `$DR_OUT/runs/` | model weights and training logs | `DR_OUT` (default `./outputs`) |
| `$DR_OUT/results/<name>/` | per-image outputs, results and the plan of each analysis | |
| `$DR_OUT/NMC_anonymised/`, `NMC_private/` | NMC input data, serial-to-file map | |
| `$DR_OUT/logs/` | one log and one `done_<step>` marker per analysis step | |

Per-image output files store absolute image paths; the code reads them relative to `.../GDRBench/images/`, so
outputs written on one machine can be analysed on another.

## 4. Data

**GDRBench (APTOS, DeepDR, FGADR, IDRiD, Messidor-2, Retinal-Lesions, DDR).** Obtain the preprocessed images as
described in `DGDR/GDRBench/README.md`, put the archive at `datasets/gdrbench_images.zip`, then

```bash
bash data_prep/prepare_gdrbench.sh     # unpack, link datasets/GDRBench/{images,splits}, build FOV masks
```

The splits are those of the GDRNet authors (`DGDR/GDRBench/splits/`).

**Retinal-Lesions release** (lesion masks, and the EyePACS grades of the same images). Unpack
`retinal-lesions-v20191227` into `datasets/_downloads/retinal_lesions_raw/retinal-lesions-v20191227/`.

**DDR and IDRiD lesion releases** (official DDR with lesion segmentations, IDRiD) under
`$DR_OUT/datasets_raw/{DDR_raw,IDRiD,IDRiD_raw}`; `data_prep/lesion_releases.py` links them to the GDRBench images.

**NMC (hospital site).** Not public (see the paper's data availability statement). The code expects, under
`$DR_OUT/NMC_anonymised/`: `images/` (original fundus photographs), `final_label.csv` (lesion codes per image),
`nmc_label/` (the text labels, used only for comparison) and `corrupt_files.txt` (names of files that fail a full
JPEG decode, one per line). `data_prep/nmc_*.py` derive everything else (anonymous serials, stages, exclusions,
splits, GDRBench-format images). No original file name or hospital pseudonym is written to any result.

## 5. Training and per-image outputs

```bash
GPU=0 bash scripts/train_all.sh                 # every section in order
GPU=0 bash scripts/train_all.sh resnet50 outputs  # or some of them
```

| Section | Models | Written to |
|---|---|---|
| `resnet50` | GDRNet ResNet-50, seed 42: `lodo-<site>` x 6 (multi-source), `all6` (pooled) | `runs/` |
| `outputs` | their per-image outputs: multi-source on its held-out site, pooled on all six | `results/outputs_multisource/`, `results/outputs_pooled/` |
| `single_source` | single-source ERM models, cross-entropy and ordinal heads, ResNet-50 / ViT-B/16 / RETFound | `runs/`, `results/single_source/` |
| `backbones` | GDRNet ViT-B/16 and RETFound; per-image outputs of every model, DDR included | `runs/`, `results/backbones/outputs/` |
| `seeds` | GDRNet ResNet-50, seeds 43 and 44, and their outputs | `runs/seeds/`, `results/seeds/outputs/` |
| `nmc` | every model on the NMC images (after `scripts/pipeline.sh` step `data_nmc`) | `results/backbones/outputs/<run>/NMC.npz` |
| `finetune` | full fine-tuning on the adjustment side (after `analysis/rq1_finetune_units.py`) | `runs/finetune/`, `results/finetune/scores/` |

`lodo-<site>` is trained on the other five GDRBench sites (`<site>` held out) and `all6` on all six, with
`DGDR/main.py --algorithm GDRNet --dg_mode DG --num_classes 5 --val_ep 10`, 100 epochs; every analysis uses the
last-epoch weights (`<run>/last/`). `training/infer_outputs.py` checks its argmax against the epoch-100 confusion
matrices in each run's `log.txt`.

## 6. Analyses

`scripts/pipeline.sh` defines the analysis steps and their order; each step runs once (its marker
`$DR_OUT/logs/done_<step>` makes later calls skip it) and first copies the frozen plans from `preregistration/`
next to the results they govern. Every analysis checks the sha256 of its plan before running.

```bash
bash scripts/reproduce_all.sh                    # every analysis, then every figure (CPU; about a day on 48 cores)
PROCS=20 bash scripts/reproduce_fig_ordering_branch.sh   # or only what one table / figure needs
```

| Group (`pipeline.sh`) | Scripts | Results |
|---|---|---|
| `data_lesions`, `data_nmc` | `data_prep/lesion_releases.py`, `data_prep/nmc_*.py` | `lesion_releases/`, `nmc/` |
| `recalibration` | `analysis/rq1_recal_benchmark*.py` (splits, k-shot draws, methods M0-M5), `rq1_recal_per_image.py` | `recal_benchmark/`, `per_image_lesion/task1/` |
| `lesion_features` | `analysis/rq4_lesion_weights.py` | `per_image_lesion/task2/` |
| `deploy` | `analysis/rq3_ddr_lesions.py`, `rq1_deploy_rules.py`, `rq4_lesion_criteria.py` | `deploy_lesion/` |
| `reference_standard` | `analysis/rq4_reader_grm.py`, `rq4_refstd_ratio*.py`, `rq4_reader_as_rater.py` | `reference_standard/` |
| `public_sites` | `analysis/run_public_sites.py` with `rq1_recal_run`, `rq1_recal_boot`, `rq4_lesion_tracking`, `rq4_lesion_distance`, `rq1_precheck`, `robust_tidy` | `public_sites/` |
| `public_sites_v1` | the same modules for ResNet-50 / ViT-B/16 only (read by the seed comparison) | `public_sites_v1/` |
| `nmc` | `analysis/rq3_nmc.py q1` (diagnosis), `q3` (branch tests, lesion profiles) | `nmc/stage2/` |
| `step1` | `analysis/step1_diagnosis.py`, `rq1_lastlayer_pilot.py`, `rq1_lastlayer.py`, `step1_fix_locked.py` | `step1_diagnosis/`, `lastlayer*/` |
| `finetune` | `analysis/rq1_finetune_units.py`, then (after training) `rq1_finetune.py` | `finetune/` |
| `seeds` | `analysis/robust_seeds_public.py`, `robust_seeds.py` | `seeds/` |
| `examples` | `analysis/rq3_image_examples.py`, `rq3_image_examples_export.py` | `image_examples/` |
| `review` | `analysis/rq1_target_attainment.py`, `rq2_label_budget.py`, `robust_ddr_split.py`, `paper_tables.py`, `rq1_retraining_amount.py`, `additional_checks.py` | `target_attainment/`, `label_amount/`, `ddr_split/`, `tables/`, `additional_checks/` |

Most analysis scripts also have a `synthetic` stage that runs the whole analysis on random scores in a scratch
folder (`--out`); it only tests the code.

## 7. Reproducing the tables and figures

Each `scripts/reproduce_*.sh` runs the analyses it needs (skipping those already done) and draws its figure to
`$DR_OUT/figures/`. Files below are under `$DR_OUT/results/`. Tables and figures are named by the beginning of
their caption in the paper.

| Paper (caption) | Script | Numbers in |
|---|---|---|
| Fig. *Step 1 diagnosis at every site and in every configuration* | `reproduce_fig_step1_overview.sh` | `step1_diagnosis/correction_20261013/diag_site_corrected.csv` (resnet50, vit, retfound), `seeds/diag_s43/diag_site.csv`, `seeds/diag_s44/diag_site.csv`: rows `metric=spec_at_sens85`, `level=group`, `head=ce`; `score` E / P2 = panels (a) / (b) |
| Table *Step 1 diagnosis* | `reproduce_table_step1.sh` | `tables/table3.csv`; † from `tables/boundary_seeds.csv` |
| Fig. *Score distributions and referral ROC curves* | `reproduce_fig_site_cases.sh` | `fig_site_cases.json` (written by `figures/fig_site_cases_data.py`; NMC model chosen by the median rule of `rq3_image_examples.py`) |
| Table *Threshold-problem branch actions* | `reproduce_table_threshold_branch.sh` | locked and T0: `public_sites/task6/fig6_referral.csv`; T0 / T1 target attainment: `target_attainment/results.csv` (cell main, k20); ΔbAcc: `public_sites/task6/table1.csv` (M2, k20, `d_bacc`); NMC: `nmc/stage2/nmc_q3.csv` (set main, group, k20) |
| Fig. *Spec85 before and after local retraining* | `reproduce_fig_ordering_branch.sh` | `finetune/finetune_results.csv` (metric spec85; methods locked / lastlayer / finetune_random; DDR and NMC multi-source = group rows) |
| Fig. *Labelled images needed for the Step 1 diagnosis* | `reproduce_fig_label_budget.sh` | `label_amount/task1_curve.csv`, `additional_checks/r6_halfagree.csv` |
| Fig. *Referral rate by lesion profile* | `reproduce_fig_lesion_profile_audit.sh` | `finetune/finetune_lesion_profile.csv`; profile sizes (fewer than 20 images not shown) from `finetune/units/*__u0.npz` |
| Fig. *Grades of two reader groups* | `reproduce_fig_reference_standards.sh` | (a) `reference_standard/task1/table_CxE.csv`; (b) `reference_standard/task1/delta_tau.csv` (logistic, H1eq), bands `reference_standard/task1/profile_ratio.csv` (logistic, ratio 0.25-4) |
| Table *Magnitude of the reference-standard difference* | `reproduce_fig_reference_standards.sh` | (a) `R.csv` rows S2 lodo-RLDR, M2, variant main: `reference_standard/task2/resnet50_s2/R.csv` (ResNet-50), `reference_standard/task2/R.csv` (ViT-B/16), `reference_standard/task2/retfound/R.csv`, `seeds/refstd_s43/R.csv`, `seeds/refstd_s44/R.csv`; (b) `reference_standard/task3/reader_as_judge.csv` |
| Supp. Table *Agreement between the Step 1 diagnoses on the two disjoint halves* | `reproduce_fig_label_budget.sh` | `additional_checks/r6_halfagree.csv` |
| Supp. Fig. *Weights placed on lesions* | `reproduce_fig_lesion_weights.sh` | (a) `per_image_lesion/task2/reader_coefs.csv` (gt0); (b) `public_sites/task6/fig2_tracking.csv` (gt0, ResNet-50 CE: S2 lodo-RLDR model rows, S1 cell rows of the four single-source models) |
| Supp. Fig. *Image examples from the lesion-profile audit* | `reproduce_fig_image_examples.sh` | `image_examples/export/selected_examples.csv`, `image_examples/export/examples/` (NMC images only where the NMC data are); circles from the Retinal-Lesions masks |
| Supp. Table *Diagnoses and results of the branch tests by backbone and training seed* | `reproduce_table_step1.sh` | diagnoses as in the overview figure; recalibration gain `public_sites/task6/table1.csv`, `seeds/seed_conclusions.csv`; target attainment `target_attainment/results.csv` (T0, k20); ordering branch `lastlayer/verdict_summary.csv`, `lastlayer/lastlayer_all_sites.csv` |
| Supp. Table *Summary of diagnoses and experimental checks by site* | compiled from the files above | plus `ddr_split/` |

Numbers that appear only in the text: out-of-sample check of Spec85 `additional_checks/r5_oos.csv`; Step 1 with
EyePACS grades `additional_checks/s17_rl_refstd.csv`; EyePACS referral rates by lesion profile `tables/rl_audit.csv`;
retraining data-amount curve `label_amount/task2_curve.csv`; DDR split `ddr_split/`.

## 8. Notes

- **Locked-rule correction.** The first Step 1 run and the first last-layer rows used one image's prediction for
  every image (`pred_M0` row 0). `analysis/step1_fix_locked.py` recomputes them; all later analyses, tables and
  figures read `step1_diagnosis/correction_20261013/` and `lastlayer/correction_20261013/`.
- **Pre-registration.** The plans in `preregistration/` are byte-identical to those frozen before the results
  were seen; they use the internal experiment IDs (E01-E32) and the original script names.
  `docs/experiment_ids.md` maps each ID to its folder and scripts here. The original runs wrote some values in
  Korean (verdicts, lesion-profile and group names); this code writes them in English (`docs/translations.md`).
- **NMC.** Images are referred to by anonymous serials (`I#####`, patients `P#####`) assigned from the sorted
  original names; the mapping is recomputed from the originals and never stored in results.
  `analysis/rq3_image_examples_export.py` writes the serial-to-file map only to `$DR_OUT/NMC_private/`.
- **Quality checks that need earlier files.** Two consistency checks compare with files from earlier pilot runs
  whose code is not included: the step-0 reproduction gate of `rq1_recal_benchmark.py`
  (`recal_benchmark/reproduce/`) and the criteria-shift comparison of `rq4_lesion_weights.py`
  (`qa_criteria_shift/`). They run when those files are present and are skipped otherwise; no result depends
  on them. The graded-response check against the `girth` package (`rq4_reader_grm.py --girth_dir`) is optional too.
- **Reproduction check.** Rerunning every analysis with this code on the original per-image outputs gave the
  original result files: identical, or identical up to the English values, the row order of tables sorted by
  those values, and floating-point roundoff below 1e-12 in a few summary tables (sums taken in a different
  order). The figures are identical; the Helvetica figures are drawn with the metric-compatible Nimbus Sans
  where Helvetica is not installed.
- **DGDR.** `docs/DGDR_local_changes.patch` is the diff against upstream commit 10f3397 (`scripts/setup_dgdr.sh`
  applies it). For the models in the
  paper the changes are: `--output` is used as given; `--save_ckpt` writes the best-validation weights and also the
  last-epoch weights to `<run>/last/`, which every analysis uses; the final test pass on the best-validation model
  is dropped, so the logged test metric is the last-epoch one. The other additions are algorithms that were
  explored and are not used in the paper.

## 9. Random seeds

numpy generators are seeded with `default_rng([seed, ...])`; the extra integers identify the site, split, draw or
label set, as written in each script.

| Purpose | Seed | Where |
|---|---|---|
| GDRNet training (main configuration; robustness seeds) | 42; 43, 44 | `training/train_gdrnet_resnet50.sh`, `training/train_gdrnet_seeds.sh` |
| Single-source models | 0 | `training/train_single_source*.sh` |
| Adjustment / evaluation splits (20) and k-shot draws (10), public sites | 20260929: `[seed, set, site, split]`, `[seed, set, site, split, k, draw]` | `analysis/rq1_recal_benchmark.py` |
| Image bootstrap; unit resampling; folds; auxiliary draws (public sites) | 20260930; 20260931; 20260932; 20260933 | `analysis/lib_public.py` |
| Reference-standard analyses | 20261001 | `analysis/lib_refstd.py` |
| NMC splits | 20261007: `[seed, 21, split]` | `data_prep/nmc_splits.py` |
| NMC diagnosis and branch tests | 20261011 | `analysis/rq3_nmc.py` |
| Step 1 diagnosis | 20261012 | `analysis/step1_diagnosis.py` |
| Last-layer retraining (pilot; all sites and adjustment draws) | 20261013; 20261014 | `analysis/rq1_lastlayer_pilot.py`, `analysis/rq1_lastlayer.py` |
| Full fine-tuning units | 20261015 | `analysis/rq1_finetune_units.py` |
| Labelled images needed, retraining amount, paper tables | 20261022 | `analysis/rq2_label_budget.py`, `analysis/rq1_retraining_amount.py`, `analysis/paper_tables.py` |
| Stand-alone procedure (default) | 20261130 | `procedure/adoption_check.py --seed` |

GDRNet training is not bit-for-bit reproducible, because the GPU randomness of its fundus augmentation is not
seeded (`DGDR/configs/defaults.py`).

## 10. License

MIT (`LICENSE`). The GDRNet authors' code (github.com/chehx/DGDR) is not part of this repository and is not covered
by this license; `scripts/setup_dgdr.sh` fetches it from its own repository.
