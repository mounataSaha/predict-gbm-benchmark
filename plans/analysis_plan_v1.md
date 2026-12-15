# Final analysis plan v1 (locked before the test set is opened)

Locked: 2026-12-02. Script: step6_final_eval_v1.py. The test set (71 subjects, Results/splits/dev_test_split_v1.csv,
sha256 5478ef48...) is evaluated exactly once with this plan. Development-set (164) results are reported alongside.

## Plans compared (one rule for all)
Every plan selects the top-V voxels inside the hole-filled t1c_bet_mask, V = voxel count of the dataset standard plan.
- Standard plan (dataset standard_plan, 15 mm margin around tumour core)
- Published U-Net plan (dataset unet_plan, reference only)
- U-Net (sigmoid of unet_pred, same rule)
- SBTC, GliODIL, PINN-GBM (their *_pred maps, same rule)
- Rank fusion: mean of the per-patient percentile ranks of U-Net, SBTC, GliODIL, PINN-GBM (no training)

## Endpoints
Primary: enhancing recurrence coverage (label 3 inside the unfilled t1c_bet_mask).
Secondary: enhancing + necrotic (labels 1, 3); full recurrence (labels 1, 2, 3).

## Pre-registered hypotheses (test set; Holm correction over the five tests)
- H1: rank fusion vs U-Net (same rule).
- H2: rank fusion vs published U-Net plan.
- H3 (trade-off): recurrence voxels are binned by distance to the pre-operative tumour (labels 1-3):
  0-5 mm (incl. inside), 5-15, 15-30, >30 mm. Per patient and bin, coverage = covered / all recurrence voxels in the bin;
  a patient enters a bin only with >= 50 enhancing-recurrence voxels in it. "Growth mean" = per-patient mean coverage of
  SBTC, GliODIL and PINN-GBM.
  - H3a: in 15-30 mm, U-Net > growth mean.
  - H3b: in >30 mm, U-Net > growth mean.
  - H3c: in 0-5 mm, growth mean > U-Net.
Tests: two-sided paired Wilcoxon; effect = mean paired difference with bootstrap 95% CI (4000 resamples, seed 0).
The direction of H3a-c is part of the hypothesis: a significant result in the opposite direction does not support it.

## Descriptive analyses (no hypothesis test claimed)
1. Failure group (standard enhancing coverage < 50%), per plan.
2. Per cohort (TUM, LUMIERE, RHUH).
3. Consensus: for each voxel, k = number of the four model plans containing it (0-4); per k: share of plan volume and
   share of enhancing recurrence.
4. Volume curve: coverage at 0.50-1.20 x V (step 0.05) for rank fusion and U-Net; smallest fraction at which the mean
   rank-fusion coverage reaches the mean standard-plan coverage at 1.0 x V.
5. Oracle ceiling: per-patient best of the plans above; mean gain over rank fusion.

## Already finished (dev only; reported, not re-run)
Tract prior pilot (null), learned fusion (LightGBM, rejected), adaptive weighting (rejected), failure prediction (AUC ~0.53).
