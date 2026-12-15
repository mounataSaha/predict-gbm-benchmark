# Analysis plan v3 - supervisor checks (post hoc, written before the run)

Status: every number produced under this plan is POST HOC / exploratory. Plans v1 and v2 and all earlier results are unchanged.
Script: step10_supervisor_checks_v1.py (run through the fresh-session runner step5_run_fresh_v2.py). No model is trained on the images; all work uses the released maps.

## Fixed for all experiments
- Locked split dev_test_split_v1.csv (dev 164 / test 71), hash checked by the runner. Development and test are reported separately.
- Eligibility per patient and group: >= 500 voxels, >= 20 enhancing-recurrence voxels, at least one non-recurrence voxel. Patient AUC = mean over eligible groups weighted by the number of recurrence voxels (as Table 8).
- Bootstrap: 4,000 patient-level resamples, seed 0. Cross-validation seed 2026. Paired tests: Wilcoxon signed-rank; Holm adjustment over the six scores (U-Net, LOTI, GliODIL, PINN-GBM, rank fusion, consensus k) within each reference, region and set.
- Regions: 1-mm rings (1-30 mm outside the whole tumour), outside-tumour shells (0-5, 5-10, 10-15, 15-20, 20-30 mm), inside the tumour.

## Experiment 1 - anatomy baselines (run first)
- Reference scores per voxel: distance to whole tumour, distance to core (labels 1,3), distance to enhancing tumour (label 3), signed distance, nearest-tumour-voxel label (ordered by development recurrence rate), CSF, GM and WM probability (sign fixed on development voxels).
- Anatomy-only model: logistic regression on all of these features (plus a non-linear variant), 20,000 sampled voxels per development patient from the domain "inside tumour + <= 30 mm", C chosen by 5-fold patient-grouped CV (seed 2026), refitted on all development patients, frozen; test patients scored once. Development patients are scored with out-of-fold predictions.
- Added value: second-stage logistic regression on [anatomy logit, model percentile rank], same folds, versus anatomy-only.
- Reported: mean AUC, paired difference (model - reference) with 95% bootstrap CI and Holm-adjusted p.
- SUCCESS RULE (fixed here), primary region = 1-mm rings, TEST set: a model beats a reference if the lower 95% bootstrap CI limit of the paired AUC difference is > 0 AND the Holm-adjusted Wilcoxon p < 0.05.
  - Level 2 ("beyond distance and tissue references"): the four models and rank fusion (U-Net, LOTI, GliODIL, PINN-GBM, rank fusion; consensus k is reported but not part of the rule) pass against distance, core distance, enhancing distance, signed distance and WM.
  - Level 3 ("beyond anatomy"): rank fusion passes against the anatomy-only model.
  - Wording of the abstract: Level 3 passes -> "beyond anatomy"; only Level 2 passes -> "beyond distance and tissue references, not shown beyond a multi-feature anatomy model"; neither -> only the weaker statement in the tables. Development results are shown but do not decide.

## Experiment 2 - GliODIL degenerate cases
Remove the GliODIL maps of tum_gbm_083 (dev) and tum_gbm_103 (test); for these two patients rank fusion and k use the three remaining models (k = 3 mapped to level 4). Re-run Tables 5, 7 (H1-H4), 8, 9 and the consensus results; show base, new and change.

## Experiment 3 - pooled and per-centre
Table 8 on all 235 patients with patient-level bootstrap CIs; per-centre (TUM, LUMIERE, RHUH) ring and inside-tumour AUC differences from distance and WM, Holm within centre; leave-one-centre-out (pooled over the two other centres, and a LOCO-refitted anatomy model scored in the held-out centre); per-patient AUC difference tested for a centre effect (one-way F test; random-intercept mixed model with likelihood-ratio test, interpreted cautiously with only three centres).

## Experiment 4 - registration noise
Each enhancing-recurrence mask is shifted by a random 3D offset of 1 mm and 2 mm (20 draws per patient, linear interpolation, threshold 0.5). 1-mm ring AUC of every score and its difference from distance; mean and range across draws, and the share of draws in which a model still beats distance (Holm-adjusted); dev and test separately.

## Experiment 5 - volume saved at equal coverage
Plan volume fraction 0.50-1.20 (step 0.01) of V; smallest fraction at which rank fusion and U-Net reach the standard plan's mean enhancing-recurrence coverage; 95% CI from 4,000 patient bootstrap resamples (crossing point found again in each resample, standard-plan mean resampled too). Descriptive; replaces the single "90% of volume" sentence.

## Experiment 6 - IDH-mutant exclusion
Exclude the four IDH-mutant RHUH patients (TCIA clinical file: RHUH-0001, -0023, -0035, -0037; the mapping to PREDICT-GBM IDs is printed and must be checked by the user). Re-run Tables 5, 7, 8 and the consensus results; show base, new and change.
