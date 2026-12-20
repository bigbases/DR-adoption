# Original experiment IDs

The analyses were run, and their plans frozen, under internal IDs (E01-E38). The plans in `preregistration/`
are kept byte-identical (their sha256 is checked before every analysis), so they still use these IDs, the
original folder names (`$DR_OUT/analyses/E<nn>`) and the original script names. This table maps them to the
names used in this repository.

| ID | Role | Results and plan folder | Code |
|---|---|---|---|
| E01 | Per-image outputs of the multi-source ResNet-50 models on their held-out site | `outputs_multisource` | `training/outputs_multisource.py` |
| E06 | Single-source models (cross-entropy and ordinal heads); recalibration functions reused later | `single_source` | `analysis/lib_recal_ce.py`, `analysis/lib_recal_ordinal.py`, `training/train_single_source.py`, `training/train_single_source.sh`, `training/train_single_source_ordinal.py`, `training/train_single_source_ordinal.sh` |
| E09 | Per-image outputs of the pooled model; per-site boundary functions reused later | `outputs_pooled` | `analysis/lib_site_boundary.py`, `training/outputs_pooled.py` |
| E10 | Criteria shift on Retinal-Lesions (QA inputs only; code not included) | `qa_criteria_shift` | - |
| E11 | Recalibration benchmark: splits, k-shot draws, methods M0-M5 | `recal_benchmark` | `analysis/rq1_recal_benchmark.py`, `analysis/rq1_recal_benchmark_weighted.py` |
| E13 | Official DDR / IDRiD lesion releases linked to the GDRBench images | `lesion_releases` | `data_prep/lesion_releases.py` |
| E14 | GDRNet ViT-B/16 and RETFound; per-image outputs of every model incl. DDR | `backbones` | `training/backbone_patch.py`, `training/infer_outputs.py`, `training/train_gdrnet_backbone.py`, `training/train_gdrnet_backbones.sh` |
| E15 | Recalibration re-run with per-image outputs (task 1); lesion features and reader weights (task 2) | `per_image_lesion` | `analysis/config_models_recal_benchmark.json`, `analysis/rq1_recal_per_image.py`, `analysis/rq4_lesion_weights.py` |
| E16 | DDR lesions, deployment rules (threshold rules, decision curves), lesion criteria of each rater | `deploy_lesion` | `analysis/lib_deploy.py`, `analysis/rq1_deploy_rules.py`, `analysis/rq3_ddr_lesions.py`, `analysis/rq4_lesion_criteria.py` |
| E17 | Reference standard: graded response model, reference-standard ratio, reader as rater | `reference_standard` | `analysis/lib_refstd.py`, `analysis/rq4_reader_as_rater.py`, `analysis/rq4_reader_grm.py`, `analysis/rq4_refstd_ratio.py` |
| E18 | Public-site analyses, ResNet-50 and ViT-B/16 (superseded by E19; read by the seed comparison) | `public_sites_v1` | `analysis/config_models_resnet50_vit.json`, `analysis/lib_public.py`, `analysis/robust_tidy_resnet50_vit.py`, `analysis/rq1_precheck.py`, `analysis/rq1_recal_boot.py`, `analysis/rq1_recal_run.py`, `analysis/rq4_lesion_distance.py`, `analysis/rq4_lesion_tracking.py` |
| E19 | Public-site analyses for every backbone (recalibration, lesion tracking, precheck, tidy tables) | `public_sites` | `analysis/config_models.json`, `analysis/robust_tidy.py`, `analysis/run_public_sites.py` |
| E20 | Reference-standard ratio for the multi-source ResNet-50 model | `reference_standard_resnet50` | `analysis/rq4_refstd_ratio_resnet50.py` |
| E21 | NMC: labels, splits, images, inference (stage 1); diagnosis and branch tests (stage 2) | `nmc` | `analysis/rq3_nmc.py`, `data_prep/nmc_common.py`, `data_prep/nmc_final_labels.py`, `data_prep/nmc_images.py`, `data_prep/nmc_labels.py`, `data_prep/nmc_splits.py`, `training/infer_nmc.py` |
| E22 | Step 1 diagnosis at every site and configuration (+ locked-rule correction of 2026-10-13) | `step1_diagnosis` | `analysis/step1_diagnosis.py`, `analysis/step1_fix_locked.py` |
| E23 | Last-layer retraining, first sites (pilot) | `lastlayer_pilot` | `analysis/rq1_lastlayer_pilot.py` |
| E24 | Last-layer retraining at every site | `lastlayer` | `analysis/rq1_lastlayer.py` |
| E25 | Full fine-tuning (units, training, analysis, lesion profiles) | `finetune` | `analysis/rq1_finetune.py`, `analysis/rq1_finetune_units.py`, `training/finetune.py` |
| E26 | Training seeds 43 and 44 | `seeds` | `analysis/config_models_seed43.json`, `analysis/config_models_seed44.json`, `analysis/robust_seeds.py`, `analysis/robust_seeds_public.py`, `training/infer_seeds.py`, `training/train_gdrnet_seed.py`, `training/train_gdrnet_seeds.sh` |
| E27 | Image examples of the lesion-profile audit | `image_examples` | `analysis/rq3_image_examples.py`, `analysis/rq3_image_examples_export.py` |
| E28 | Target attainment of the threshold rules | `target_attainment` | `analysis/rq1_target_attainment.py`, `analysis/lib_review.py`, `figures/fig_site_cases_data.py` |
| E29 | Labels needed for the diagnosis (task 1) and for retraining (task 2) | `label_amount` | `analysis/rq2_label_budget.py`, `analysis/rq1_retraining_amount.py` |
| E30 | DDR split check | `ddr_split` | `analysis/robust_ddr_split.py` |
| E31 | Paper tables (plan not distributed: it describes the private NMC data files) | `tables` | `analysis/paper_tables.py` |
| E32 | Additional checks (out-of-sample Spec85, disjoint halves, EyePACS reference; plan not distributed) | `additional_checks` | `analysis/additional_checks.py` |
| E34 | Review checks (NMC patient-level Step 1, Spec85 interval coverage and BCa, site and site-model-pair resampling of the label-amount agreement, NMC referable images without microaneurysms; plan not distributed) | `review_checks` | `analysis/review_checks.py` |
| E35 | DDR lesion-profile referral rates of the fully fine-tuned models (post hoc; plan not distributed) | `finetune_ddr_profile` | `analysis/rq3_ddr_finetune_profile.py` |
| E37 | ReachCheck vs recalibrating at once and checking on the other half of the labels (plan not distributed) | `reach_vs_recal` | `analysis/rq2_reach_vs_recal.py` |
| E38 | Step 1 diagnosis agreement on random samples drawn without grade stratification (plan not distributed) | `unstratified_sampling` | `analysis/rq2_unstratified.py` |

Original script names in the plans map to the files above (for example E22 `diag.py` = `analysis/step1_diagnosis.py`,
E22 `fix_locked_20261013.py` = `analysis/step1_fix_locked.py`, E28-E32 `e28_thresholds.py` ... `e32_reanalysis.py` =
the files in the E28-E32 rows, E34 `e34_reanalysis.py` = `analysis/review_checks.py`, E35 `e35_ddr_profile.py` = `analysis/rq3_ddr_finetune_profile.py`,
E37 `e37_reach_vs_recal.py` = `analysis/rq2_reach_vs_recal.py` and E38 `e38_unstratified.py` = `analysis/rq2_unstratified.py`,
whose result files drop the `e34_` / `e35_` prefix or are named after their folder). `analysis/step1_rule_check.py` re-reads saved results and has no plan. Values written in Korean by the original runs (verdicts, profile names, group
names) are written in English by this code; `docs/translations.md` lists each pair.
