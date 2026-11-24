# fair_compare: CORAL vs CE, single-source models, same estimator

- Script: `experiments/E06_single_source_ordinal/analyze_fair_compare.py`
- Inputs: 18 CORAL runs (`20260821_ERM_coral_{bb}_single-{SRC}`) and 18 CE runs (`20260911_ERM_ce_{bb}_single-{SRC}`), `all_domains.npz` only. No training, no GPU.
- Backbones are reported separately and never averaged together.

## Pre-registered interpretation criteria

**Written 2026-09-29 14:57 KST (date at folder creation: 14:56:57; file mtime below), before any analysis A/B/C number was computed.**
The self-check (CORAL few-shot and CE raw bAcc vs the stored JSONs) had already been run and matched exactly. No other number from this analysis had been seen.

### As requested

- **A:** per backbone, compare the k=5 bAcc difference (CORAL − CE) on the 30 pairs.
  - |mean difference| ≤ 0.01 and the sign test is not significant → **equivalent**.
  - CORAL higher by > 0.01 and the sign test is significant → **CORAL better**. The reverse → **CE better**.
  - The non-monotone rate is reported as a number only.
- **B:** same rule (k=5, binary referral bAcc, ±0.01, sign test). The change in 5-grade bAcc is not used for the verdict.
- **C:** report where the rank order changes. No interpretation.

### Details not specified in the request (my own choices, fixed now)

1. **Sign test.** Two-sided exact binomial test on the per-pair differences in 50-repeat mean bAcc. Ties (difference exactly 0) are dropped. α = 0.05. `scipy.stats.binomtest(n_pos, n_nonzero, 0.5)`.
2. **Cases the rule does not cover:**
   - |difference| ≤ 0.01 but the sign test is significant;
   - |difference| > 0.01 but the sign test is not significant.

   Both are labeled **"undecided (outside criteria)"** and reported with the numbers.
3. **Primary verdict** uses all 30 pairs, FGADR-source pairs included. The 24-pair version (FGADR source excluded) is computed with the same rule and labeled **secondary**.
4. **Recovery** = (few-shot − Raw) / (Oracle − Raw) per pair, averaged over pairs.
   - Pairs with Oracle − Raw ≤ 0.005 are excluded from that mean (NaN), and their count is reported.
   - The ratio of means, (mean few-shot − mean Raw) / (mean Oracle − mean Raw), is also reported.
5. **Raw and Oracle** are computed on the full target, as in the existing few-shot script. Few-shot is scored on the held-out images, also as in the existing script.
6. **Macro F1** uses `f1_score(average='macro', labels=0..4, zero_division=0)`, as in `analyze_fewshot_ce.py`.
7. **Non-monotone rate (A).**
   - A repeat counts as non-monotone when the per-grade means of the sampled images (after the existing gap-filling, which never triggers here because every target has all 5 grades) are not strictly increasing, 0<1<2<3<4.
   - Rate = non-monotone repeats / 50, averaged over pairs.
8. **B, "other boundaries stay Raw".** CE's Raw prediction is an argmax, not a threshold on E_ce, and CORAL's Raw prediction counts σ>0.5, not a threshold on E_coral. So neither model has Raw boundaries on the 1-D score. The rule used for both models is:
   - Referral decision = [score > b₁₂].
   - 5-grade prediction = the Raw grade, clipped to be ≥ 2 if referred and ≤ 1 if not.
   - The Raw referral decision is [Raw grade ≥ 2].
9. **B, in-sample upper bound.** b₁₂ is chosen on the full target to maximize binary referral bAcc over 200 evenly spaced candidates between min and max of the score. This is the same grid as the existing Oracle.
10. **B, evaluation set.** B is evaluated on the target minus the sampled grade-1 and grade-2 images. Raw and the in-sample upper bound are on the full target.
11. **B, sampling.** With `RandomState(seed)`, draw k images of grade 1, then k of grade 2, for seed = 0..49. A (k=1,5,10,20) uses the existing protocol unchanged: `RandomState(seed)`, k per grade in order 0..4. The same indices go to CORAL and CE, which requires the images to be in the same order in both npz files. This is asserted per source (labels and domains arrays equal).
12. **C.**
    - AUC for grade > k vs ≤ k, k = 0..3, on the full target with the raw 1-D score. Spearman ρ between score and grade.
    - Ranks compare the 6 (backbone × model) cells by the 30-pair mean of Raw bAcc, mean AUC and ρ. The within-backbone CORAL vs CE order is also compared.
