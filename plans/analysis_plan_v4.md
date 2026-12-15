# Analysis plan v4 - plan-level coverage against anatomy-only plans (post hoc, written before the run)

Status: every number produced under this plan is POST HOC / exploratory. Plans v1-v3 and all earlier results are unchanged.
Why this plan exists: plan v3 (AUC) found that the four models and rank fusion beat whole-tumour distance, signed distance and white-matter probability
but were not shown to beat core/enhancing distance or the anatomy-only model. Plan v4 asks the same question on the paper's own primary endpoint,
iso-volumetric enhancing-recurrence coverage, which plan v3 did not examine.
The locked test set (71 patients) was already scored in plans v1-v3, so this is a second look at the same test patients: it is not an untouched test.
Script: step11_plan_v4_coverage_v1.py (run through the fresh-session runner step5_run_fresh_v2.py, after the step10 run). No model is trained on the images.
No new model is fitted: the anatomy scores are the frozen scores of the step10 run (development patients: out-of-fold; test patients: model fitted on development only).
Not repeated here, because they were run and failed their pre-registered rules in November (development set): additive tract prior,
gradient-boosted learned fusion with anatomy and tract features, patient-adaptive weighting.

## Fixed for all comparisons
- Locked split dev_test_split_v1.csv (dev 164 / test 71), analysed patients as in Table 5 (235). Development and test are reported separately; a pooled row is descriptive.
- Plan = the V highest-scoring voxels, V = number of voxels of the standard plan (iso-volumetric), enhancing-recurrence coverage = share of enhancing-recurrence voxels inside the plan.
- Like-for-like candidate domain: every plan below (anatomy and model plans alike) is chosen among the voxels inside the tumour or within 30 mm of it, because the anatomy scores exist only there.
  Table-5 plans (whole brain) are reported next to them, with the difference caused by the restriction.
- Paired differences in percentage points; 95% bootstrap CI over patients (4,000 resamples, seed 0); paired Wilcoxon signed-rank test; Holm adjustment over the plans listed in each family, within split.
- Equivalence margin: +-2.0 percentage points (roughly two thirds of the largest test-set gain of any model plan over the standard plan in Table 5, +2.8 pp for U-Net: 78.97 vs 76.17). A difference is called equivalent if its 90% bootstrap CI lies inside the margin.

## Plans compared (all at 1.00 x V unless stated)
standard (Table 5, fixed), dcore (the V voxels nearest to the tumour core; a distance-only plan), anat (anatomy-only logistic model), anat_nl (non-linear anatomy variant),
unet, sbtc (LOTI), gliodil, pinngbm, rank_fusion, and the second-stage "added value" plans anat+unet, anat+sbtc, anat+gliodil, anat+pinngbm, anat+rank_fusion (anatomy logit plus one model rank, fitted on development patients).

## Comparison families (Holm within each family and split)
1. model plan minus anat (five model plans: unet, sbtc, gliodil, pinngbm, rank_fusion).
2. model plan minus anat_nl (same five).
3. added value: anat+model minus anat (five).
4. anatomy added to the model: anat+model minus the same model plan (five).
5. versus distance only: model plans and anat minus dcore (six).
6. versus the Table-5 standard plan: anat and the five model plans minus standard (six).

## SUCCESS RULE (fixed here), TEST set, family 1 and family 3
A plan beats the anatomy-only plan if the lower 95% bootstrap CI limit of the paired coverage difference is > 0 AND the Holm-adjusted Wilcoxon p < 0.05.
- C1 ("model plan beats anatomy plan at equal volume"): rank_fusion minus anat passes (family 1).
- C2 ("a model adds coverage to anatomy"): anat+rank_fusion minus anat passes (family 3).
Wording of the abstract and conclusions:
- C1 or C2 passes -> the paper may say that model scores add coverage beyond anatomy at equal volume (naming which of the two passed; the other stays a descriptive result).
- Neither passes and rank_fusion minus anat is equivalent within +-2 pp -> the paper says that the anatomy-only plan reaches equivalent coverage (give the difference and CI).
- Neither passes and equivalence is not shown -> the paper says that no difference was shown and that the interval is too wide to claim equivalence (give the CI).
Development results are shown but do not decide.

## Volume saved at equal coverage (descriptive)
Plan volume fraction 0.50-1.20 (step 0.01) of V. For rank_fusion, unet, anat, anat+rank_fusion and dcore: smallest fraction at which the mean enhancing coverage reaches the mean coverage of the standard plan;
95% CI from 4,000 patient bootstrap resamples (crossing point found again in each resample). Also the mean coverage curve with a 95% bootstrap band for each plan and split.

## Where the plans may differ: failure group and centres (descriptive, no decision)
Mean coverage and the paired differences rank_fusion minus anat, unet minus anat, anat+rank_fusion minus anat, for: all patients, failure patients, non-failure patients, and each centre (TUM, LUMIERE, RHUH), dev and test.
Caution fixed here: the failure flag of the locked split is defined from the standard plan's own enhancing coverage (< 50%), so it selects patients on an outcome of the standard plan.
Any plan that differs from the standard plan will look better in that group (regression to the mean). The dcore plan, which behaves like the standard plan, is the reference for that bias.
Failure-group differences are therefore reported as descriptive only and are not used in the abstract as evidence of benefit.

## Checks printed with the results
- the number of enhancing-recurrence voxels in the cache equals n_enh of the step10 coverage table for every patient;
- mean coverage of the dcore plan next to the standard plan (they should be close; the standard plan is a 15 mm margin around the core);
- coverage of the like-for-like model plans at 1.00 x V next to the Table-5 value of the same plan.
