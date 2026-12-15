# Analysis plan v2: distance-controlled consensus analysis (post hoc, locked before running)

Locked: 2026-12-02, after the single run of analysis plan v1 (Results/final_eval/final_20261201_225400).
This analysis was NOT part of plan v1. It was added after plan v1 showed a strong consensus gradient, to test whether
that gradient is more than a distance effect. It is reported as post hoc. Script: step7_consensus_distance_v1.py.

## Definitions (identical to plan v1)
- Four model plans: top-V voxels of U-Net (sigmoid), SBTC, GliODIL, PINN-GBM inside the hole-filled t1c_bet_mask,
  V = dataset standard-plan voxel count. k = number of the four plans that contain a voxel (0-4).
- Target: enhancing recurrence (label 3) inside the unfilled t1c_bet_mask.
- d = Euclidean distance (mm) to the pre-operative tumour (labels 1-3); d = 0 inside the tumour.

## Shells
inside (d = 0), (0,5], (5,10], (10,15], (15,20], (20,30] mm. Voxels beyond 30 mm are not analysed.
A patient-shell is eligible if it holds >= 500 voxels, >= 20 recurrence voxels and >= 1 non-recurrence voxel.

## Primary endpoint (H4)
For each eligible patient-shell: AUC of k for recurrence (Mann-Whitney, ties averaged).
Per patient: mean of shell AUCs weighted by recurrence voxels ("distance-controlled AUC").
H4: distance-controlled AUC > 0.5. Test: one-sample Wilcoxon signed-rank on (AUC - 0.5), two-sided, reported with
the mean, median and bootstrap 95% CI of the mean (4000 resamples, seed 0).
Order: development set (164) first, then the test set (71) with the identical rule.
H4 is "replicated" only if both sets show mean AUC > 0.5 with p < 0.05.

## Secondary (descriptive)
1. Sensitivity: the same AUC computed within 1-mm distance rings (outside the tumour, 0-30 mm) instead of shells.
2. Within each shell: AUC of the remaining distance (-d) for comparison, and AUC of the continuous rank-fusion score.
3. Recurrence density (per 1000 voxels) by shell x k, per split and per centre.
4. Per-centre distance-controlled AUC.

## Example figure data (no statistics)
Pre-specified selection from the test set of plan v1 (per_subject.csv): (a) the patient whose rank-fusion enhancing
coverage is closest to the test median; (b) among test failures, the patient with the largest U-Net minus rank-fusion
coverage. For each: the axial slice with the most enhancing-recurrence voxels is saved (white-matter map, tumour labels,
recurrence, k-map, standard plan, U-Net plan) for a qualitative figure.
