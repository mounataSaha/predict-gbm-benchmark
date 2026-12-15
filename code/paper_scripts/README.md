# Paper scripts

Scripts that produce the figures, the tables and the compiled PDFs of the paper
"Beyond recurrence coverage: auditing deep-learning and biophysical models for
glioblastoma radiotherapy targets against distance and anatomy baselines".

They read the result CSVs written by the analysis scripts in `../Step4_Pilot/`
(mainly `step10_supervisor_checks_v1.py` and `step11_plan_v4_coverage_v1.py`).
No number in the paper is typed by hand.

## Figures and tables

Set two environment variables before running:

    export GBM_DATA=/path/to/result_csvs   # folder holding the CSV files below
    export GBM_OUT=/path/to/output         # created if missing

| Script | Reads | Writes |
|---|---|---|
| make_fig2.py | nothing (drawn from text) | Fig2_workflow_v3 (png, pdf) |
| make_fig3.py | p4_per_patient.csv | Fig3_coverage_v2 (png, pdf), fig3_values.csv |
| make_fig6.py | exp1_scores.csv | Fig6_ranking_beyond_distance_v2 (png, pdf) |
| gen_tables.py | exp1_scores, exp1_pairs, p4_means, p4_pairs, p4_volume_saved, p4_groups | tab_auc.tex, tab_cov4.tex, tab_volume.tex, tab_groups.tex (main-text tables) |
| gen_supp_tables.py | exp1_pairs, exp1_added_value, exp1_scores, exp3_pairs, exp3_interaction, exp4_summary | supp_t6.txt (Supplementary Tables 6-11, LaTeX) |

Note on `gen_tables.py`: the four table files it writes match the ones used in the
paper exactly, except that three row labels in `tab_volume.tex` were shortened by hand
to fit the column width ("Anatomy-only, non-linear" -> "Anatomy, non-linear", and so on).
All numbers are identical.

## Reference check

`verify_refs.py` checks every entry of `references.bib` against Crossref
(title, first author and year) and reports mismatches. It needs network access.

## Rebuilding the PDFs

`latex_build/` holds the manuscript in parts plus the scripts that assemble it:

    cd latex_build
    ./build.sh          # writes main.tex, supplementary.tex and both PDFs

`asm.py` builds `main.tex` from `parts_pre.txt` (preamble), `parts_fm.txt` (title,
authors, abstract), `parts_body.txt` (the body), `lim.txt`, `conc2.txt`,
`conc_add.txt` and `app_block.txt`. `supp.py` builds `supplementary.tex` from the
same preamble plus `supp_t5.txt`, `supp_t6.txt` and `supp_note.txt`. `build.sh` then
runs pdflatex and bibtex three times each and prints any errors.
`references.bib`, `figures/` and `tables/` must be copied into `latex_build/` first
(they are in `../../../Paper/submission/`).

## Not in this folder

* Supplementary Table 5 (GliODIL removal and IDH exclusion): `supp_t5.txt` was
  assembled from the exp2_* and exp6_* result CSVs without a script.
* Figures 1, 4, 5, 7, 8, 9 and 10 were made in an earlier phase; their scripts
  were not kept.
