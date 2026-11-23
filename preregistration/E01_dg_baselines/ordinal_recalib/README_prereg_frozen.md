# ordinal_recalib: ordinal decision + per-site boundary recalibration on GDRNet LODO models

- Script: `experiments/E01_dg_baselines/analyze_ordinal_recalib.py`
- Inputs:
  - `target_outputs/*.npz`, written by `experiments/E01_dg_baselines/prep_gdrnet_lodo_target_outputs.py`. That script ran inference on GPU 2 only; there was no training.
  - Order-quality reference: the existing single-source CE ResNet-50 models, `results/ce/source_{S}/all_domains.npz`.
- **Scope: GDRNet only.** ERM was requested too, but no ERM CE LODO weights and no saved ERM target outputs exist anywhere under `/data_ssd/DR_GM`. The E01 ERM runs kept only log.txt and tensorboard. Training is out of scope, so every ERM cell is reported as "no input". This was decided before this file was written and before any analysis number existed. The user agreed ("gdrnet만 해봐").

## Self-check (done before this file was written)

**Reference numbers.** The E01 values (GDRNet .459/.506/.466/.440/.475/.515, mean .477; ERM mean .369) are **epoch-100 (last-epoch) test confusion matrices** from each run's log.txt. They are not the trailing `epoch: 110` line, which is the best-val checkpoint re-evaluated. `DGDR/main.py` says the reported metric is the last-epoch one.
- ERM, recomputed from the logs:
  - epoch 100: .414/.345/.347/.388/.343/.375, mean .369 (matches).
  - best checkpoint: mean .381.

**Weights.** The E01 GDRNet runs (20260803/0804/0817) kept no weights. The E07 runs `20260901_GDRNet_ce_resnet50_lodo-{T}` reproduce the E01 logs exactly: every test confusion matrix at epochs 10 to 110, all 6 targets. Their `last/` folder is the epoch-100 state.

**Inference.** Target-only inference from `last/` gives **the same confusion matrix as the log's epoch-100 matrix, for all 6 targets**:
- bAcc .4592/.5064/.4657/.4400/.4749/.5147, mean .4768.
- The batch size must be 16, the training-time eval batch. At batch 64 one MESSIDOR image flips: its logit gap is 1.7e-3, and batch 64 moves logits by up to 8e-3, so MESSIDOR goes to .4757. Batch 16 was fixed before any analysis number existed.

## Pre-registered interpretation criteria

**Written 2026-09-29 15:43 KST (`date` at writing: 15:43:04), before any number of conditions 2–6, referral or order quality was computed.** Only the Raw argmax self-check above had been seen.

### As requested

- **Main verdict (GDRNet).**
  - Gain at k=5 = (recalibration − Raw), averaged over the 6 targets.
  - Gain ≥ +0.02 and positive in ≥ 5/6 targets → **"추가 이득 있음"**.
  - 0 ≤ gain < 0.02 → **"작은 이득"**.
  - Gain < 0 → **"이득 없음"**.
  - ERM: same rule, but reported as "no input" (see Scope).
- **(Recalibration − full head)** per k: sign and size only, no verdict.
- **(Default cuts − Raw):** reported as is.
- **Order quality:** non-monotone pair counts and AUCs are reported side by side (GDRNet LODO vs the single-source CE reference; ERM LODO = no input), with no interpretation.
- **Referral.**
  - At k=5, the change in binary bAcc from 1|2-only recalibration, judged by the same rule: ≥ +0.02 with ≥ 5/6 positive, 0 to 0.02, or < 0.
  - Sensitivity, specificity and alarm rate are reported without a verdict.

### Details not specified in the request (my choices, fixed now)

1. **Score.** E = Σ_j j·softmax_j, from the float32 logits in the npz (native dtype).
2. **Sampling (main conditions).** The existing protocol: `np.random.RandomState(seed)`, seed = 0..49, `rng.choice(idx_c, size=min(k, n_c), replace=False)` for c = 0..4 in order, k ∈ {1, 5, 10, 20}. Conditions 3, 4 and 5 use the same indices in each repeat. All few-shot conditions are scored on the target minus the sampled images.
3. **Gain definition (primary).**
   - Per target: mean over 50 repeats of [recalibration bAcc − Raw argmax bAcc], **both computed on the same held-out images** of that repeat (paired).
   - Secondary, reported but not used for the verdict: the existing E06 convention, i.e. mean recalibration bAcc on held-out images minus Raw bAcc on the full target.
   - "Positive in a target" means the per-target primary gain is > 0.
4. **Cases the rule does not cover.** Gain ≥ 0.02 but positive in < 5/6 targets → **"판정 보류 (기준 밖)"**, reported with the numbers.
5. **Recalibration (condition 3).**
   - `estimate_boundaries_midpoint` from `analyze_fewshot_coral.py`: the midpoint of consecutive per-grade E means of the k-shot sample. Prediction = number of boundaries exceeded.
   - No sorting or other fix is applied when the means are not monotone. This is as in E06, and the non-monotone rate is reported.
6. **Bias-only (4) and full head (5).**
   - Exactly as `analyze_fewshot_ce.py`, with W and b taken from `last/best_classifier.pth`.
   - Bias-only: LBFGS, b starts at zeros, W frozen, max_iter 200.
   - Full head: LBFGS from (W, b), CE + 1e-3‖W‖², max_iter 300.
   - Prediction = argmax.
7. **Raw (1), default cuts (2) and oracle (6)** are computed on the full target.
   - Oracle = `oracle_boundaries` (greedy, 3 passes, 200-point grid over [min E, max E], in-sample).
   - Raw is also computed on each held-out set, for the paired gain.
8. **Macro F1:** `f1_score(average='macro', labels=0..4, zero_division=0)`.
9. **Referral** (referable = grade ≥ 2).
   - Sampling: `RandomState(seed)`, k grade-1 images, then k grade-2 images, seed 0..49, k ∈ {1, 3, 5, 10}.
   - 1|2 cut: b₁₂ = midpoint of the two sample means of E. The decision is E > b₁₂. The other default cuts (0.5, 2.5, 3.5) do not affect the binary decision.
   - Scoring is on the target minus the 2k sampled images. Raw argmax referral (argmax ≥ 2) and default-cut referral (E > 1.5) are computed on the same held-out images for the paired change, and also on the full target.
   - In-sample optimum: the b₁₂ that maximizes binary bAcc over 200 evenly spaced points in [min E, max E] on the full target.
   - **The referral verdict compares 1|2-only recalibration with Raw argmax referral** (paired, held-out). The change against default-cut referral is also reported, without a verdict.
   - Metrics: sensitivity, specificity, binary bAcc = (sens + spec)/2, alarm rate = fraction referred.
10. **Order quality** (full target, no recalibration).
    - AUC of E for grade > j vs ≤ j, j = 0..3, and their mean.
    - Spearman ρ(E, grade).
    - Per-grade E means: count and list the adjacent pairs (c, c+1) with mean[c] ≥ mean[c+1].
    - **Single-source reference for target T:** the 5 single-source CE ResNet-50 models whose source ≠ T, on T's images from their `all_domains.npz`. Each metric is averaged over the 5 models, and non-monotone pairs are summed over the 5.
11. **Non-monotone rate in few-shot:** the fraction of the 50 repeats in which the k-shot grade means are not strictly increasing. Reported only.
12. **FGADR as target** is included in the 6-target mean, as requested. Following the project convention (FGADR goes to the appendix), a 5-target mean without FGADR is also reported, marked secondary. It is not used for any verdict.
