# predict-gbm-benchmark

Code, analysis plans and result files for the paper

> **Beyond recurrence coverage: auditing deep-learning and biophysical models for
> glioblastoma radiotherapy targets against distance and anatomy baselines**
> Mounata Saha, Apurbo Biswas, A S M Ahsanul Sarkar Akib

The study audits four released glioblastoma target models (U-Net, LOTI, GliODIL,
PINN-GBM), their rank fusion and a consensus count on the public PREDICT-GBM
benchmark. Patients were split once into a development set (n = 164) and a locked
test set (n = 71) before any model output was examined, and every analysis plan was
written and hashed before it was run.

## What is here

```
code/
  step0_qc/            dataset, label-geometry and affine audits
  step1_data_prep/     orientation checks and data preparation
  step2_baseline/      coverage of the standard plan
  step3_tract_prior/   registration and tract-prior warping
  step4_pilot/         step4-step11: the analyses reported in the paper
  step5_full_experiment/, step6_model_training/, step7_figures/
  scripts/, utils/     audit and comparison helpers
  paper_scripts/       scripts that build the paper's tables and figures
plans/                 analysis plans v1-v4 with their SHA-256 hashes
splits/                the locked development/test split and its SHA-256 hash
results/               the result files the paper reports
requirements.txt
```

## The analyses behind the paper

| Script (`code/step4_pilot/`) | What it does | Results |
|---|---|---|
| `step6_final_eval_v1.py` | plan v1 confirmatory test-set evaluation (H1-H3) | `results/` |
| `step7_consensus_distance_v1.py` | consensus within distance shells (plan v2, post hoc) | `results/` |
| `step8_audit_checks_v1.py` | audit checks | `results/audit_*/` |
| `step9_reviewer_checks_v1.py` | reviewer-requested checks | `results/rc_*/` |
| `step10_supervisor_checks_v1.py` | the six experiments E1-E6 of plan v3 | `results/sc_20261214_052337/` |
| `step11_plan_v4_coverage_v1.py` | plan-level coverage against the anatomy-only plan (plan v4) | `results/p4_20261214_071136/` |

Each notebook in `code/step4_pilot/` sets `RUN_SCRIPT` and runs the matching script
through `step5_run_fresh_v2.py`.

## Rebuilding the paper's tables and figures

`code/paper_scripts/` reads the result CSV files and writes the LaTeX tables and the
figures. Nothing is typed by hand.

```bash
export GBM_DATA=results/sc_20261214_052337   # plus the plan v4 CSVs from results/p4_20261214_071136
export GBM_OUT=out
python code/paper_scripts/gen_tables.py        # main-text tables
python code/paper_scripts/gen_supp_tables.py   # Supplementary Tables 6-11
python code/paper_scripts/make_fig2.py         # study workflow
python code/paper_scripts/make_fig3.py         # coverage figure
python code/paper_scripts/make_fig6.py         # ranking figure
```

`code/paper_scripts/README.md` lists which CSV each script reads.

## Data

The imaging data are not in this repository. The preprocessed PREDICT-GBM release is
public on Hugging Face at <https://huggingface.co/datasets/LZimmer/PREDICT-GBM>
(revision `a590fa11daed9b2b32a196db38ed8f982b3263e1`, MIT licence). The RHUH-GBM source
data are on The Cancer Imaging Archive (<https://doi.org/10.7937/4545-c905>, CC BY 4.0)
and the LUMIERE data are described in its own publication.

The patient identifiers in `results/` are the identifiers of those public datasets.

## Reproducibility notes

* `code/step4_pilot/step10_supervisor_checks_v1.py` and `step11_plan_v4_coverage_v1.py`
  were written for Google Colab and read `step5_run_fresh_v2.py` from a Google Drive
  path. Change that path before running them elsewhere.
* `code/paper_scripts/` takes its input and output folders from the environment
  variables `GBM_DATA` and `GBM_OUT`, so those scripts run anywhere.
* The analysis plans are hashed. `plans/` holds the plan documents, and the
  `plan_sha256.txt` file inside each result folder holds the hash of the plan that
  produced it.

## Not in this repository

* The scripts for Figures 1, 4, 5, 7, 8, 9 and 10, which were written in an earlier
  phase and were not kept.
* The code for Supplementary Table 5, which was assembled from the `exp2_*` and
  `exp6_*` result files without a script.
* The manuscript source.

## Licence

MIT, see `LICENSE`.
