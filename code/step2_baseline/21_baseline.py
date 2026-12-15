# -*- coding: utf-8 -*-
"""
21_baseline.py

Corrected baseline. Replaces 06_coverage_all.py.

Defects in 06_coverage_all.py that this script fixes
----------------------------------------------------
  1. Corrupt plan files were included. In tum_gbm_103 the gliodil plan
     contains 8,927,710 of 8,928,000 voxels, that is the whole image volume,
     so its coverage is 100 per cent by construction and it inflates the
     gliodil mean. In tum_gbm_083 the lmi plan is empty, so its coverage is
     0 per cent and it deflates the lmi mean. Both are now detected and
     excluded, and both are listed in the exclusion log.
  2. Excluded subjects were dropped silently. The four subjects without
     enhancing recurrence are now written to a CSV so the exclusion flow can
     be reported.
  3. gliomap exists for 111 subjects and was averaged next to methods that
     have 239. A paired comparison restricted to the subjects where every
     method is available is now reported separately.
  4. Cohort labels were derived by string splitting and came out as
     "Patient" and "tum_gbm". They are now mapped to LUMIERE, TUM and RHUH.
  5. No statistics. Paired Wilcoxon signed-rank tests against the standard
     plan, with bootstrap confidence intervals on the mean difference, are
     now reported. A two point difference cannot be interpreted without them.
  6. The benchmark evaluates three recurrence definitions. Only two were
     computed. All three are now reported: enhancing only, enhancing plus
     necrotic, and full recurrence including oedema.
  7. Volume was recorded but never shown beside coverage, so an unequal
     comparison could pass unnoticed. The volume ratio against the standard
     plan is now a column of the main table.
  8. Volumes and overlaps were computed over the whole image. The benchmark
     restricts them to the brain mask. The mask is now applied.
  9. The script crashed on an empty result set at rows[0].keys().

Label meaning, confirmed visually in label_qc.png for Patient-002:
    1 necrotic core, 2 oedema, 3 enhancing tumour, 4 resection cavity.
Label 4 is a surgical cavity and is excluded from every recurrence
definition.

Read-only with respect to the dataset. Writes new CSV files and a figure.
"""

import os
import glob
import csv

import numpy as np
import nibabel as nib
from scipy import stats

PROJ = r"D:\brain_tumor_project"
DATA = os.path.join(PROJ, "predict_gbm")
OUT = os.path.join(PROJ, "results")
os.makedirs(OUT, exist_ok=True)

PLANS = ["standard_plan", "unet_plan", "sbtc_plan", "lmi_plan",
         "gliodil_plan", "pinngbm_plan", "gliomap_plan"]
REFPLAN = "standard_plan"

# A plan is rejected if it is empty or if its volume departs from the
# standard plan by more than this fraction. The benchmark constructs the
# model plans to be iso-volumetric, so anything outside this band is a
# broken file rather than a design difference.
VOL_TOL = 0.10

COHORT = {"Patient": "LUMIERE", "tum_gbm": "TUM", "RHUH": "RHUH"}

RECDEF = [("enh", [3], "enhancing only"),
          ("enh_nec", [1, 3], "enhancing + necrotic"),
          ("full", [1, 2, 3], "full, incl. oedema")]

LINE = "=" * 78


def load(p):
    return np.asanyarray(nib.load(p).dataobj)


def cohort_of(name):
    key = name.rsplit("-", 1)[0].rsplit("_", 1)[0]
    return COHORT.get(key, key)


def boot_ci(d, n=4000, seed=0):
    """Percentile bootstrap confidence interval for the mean of d."""
    d = np.asarray(d, float)
    if d.size < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n, d.size))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


print(LINE)
print("  PASS 1 : inventory and validity")
print(LINE + "\n")

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))
print("  subject folders :", len(subs))

excluded = []
bad_plan = []
usable = []

for i, s in enumerate(subs, 1):
    name = os.path.basename(s)

    recf = os.path.join(s, "recurrence_preop.nii.gz")
    if not os.path.exists(recf):
        excluded.append((name, "recurrence_preop.nii.gz missing"))
        continue

    rec = load(recf)
    if (rec == 3).sum() == 0:
        excluded.append((name, "no enhancing recurrence voxels"))
        continue

    mf = os.path.join(s, "t1c_bet_mask.nii.gz")
    if not os.path.exists(mf):
        excluded.append((name, "t1c_bet_mask.nii.gz missing"))
        continue

    brain = load(mf) > 0

    reff = os.path.join(s, REFPLAN + ".nii.gz")
    if not os.path.exists(reff):
        excluded.append((name, REFPLAN + " missing"))
        continue

    v_ref = int(((load(reff) > 0) & brain).sum())
    if v_ref == 0:
        excluded.append((name, REFPLAN + " is empty"))
        continue

    ok_plans = {}
    for p in PLANS:
        f = os.path.join(s, p + ".nii.gz")
        if not os.path.exists(f):
            continue
        v = int(((load(f) > 0) & brain).sum())
        if v == 0:
            bad_plan.append((name, p, "empty", "0 voxels"))
            continue
        ratio = v / v_ref
        if abs(ratio - 1.0) > VOL_TOL:
            bad_plan.append((name, p, "volume out of tolerance",
                             "ratio %.3f" % ratio))
            continue
        ok_plans[p] = (v, ratio)

    usable.append((s, name, ok_plans, v_ref))

    if i % 40 == 0:
        print("   ...%3d / %d" % (i, len(subs)))

print("\n  usable subjects  :", len(usable))
print("  excluded subjects:", len(excluded))
for n, r in excluded:
    print("      %-18s %s" % (n, r))

print("\n  rejected plan files:", len(bad_plan))
for n, p, r, d in bad_plan:
    print("      %-18s %-16s %-26s %s" % (n, p, r, d))

with open(os.path.join(OUT, "exclusions.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["subject", "level", "item", "reason", "detail"])
    for n, r in excluded:
        w.writerow([n, "subject", "", r, ""])
    for n, p, r, d in bad_plan:
        w.writerow([n, "plan", p, r, d])
print("\n  written:", os.path.join(OUT, "exclusions.csv"))

if not usable:
    print("\n  [X] no usable subjects, nothing further to do")
    raise SystemExit(1)

print("\n" + LINE)
print("  PASS 2 : coverage")
print(LINE + "\n")

rows = []
for i, (s, name, ok_plans, v_ref) in enumerate(usable, 1):
    rec = load(os.path.join(s, "recurrence_preop.nii.gz"))
    brain = load(os.path.join(s, "t1c_bet_mask.nii.gz")) > 0

    targets = {}
    for key, labels, _ in RECDEF:
        t = np.isin(rec, labels) & brain
        targets[key] = (t, int(t.sum()))

    for p, (vol, ratio) in ok_plans.items():
        plan = (load(os.path.join(s, p + ".nii.gz")) > 0) & brain
        row = {"subject": name, "cohort": cohort_of(name),
               "plan": p, "plan_vox": vol, "vol_ratio": round(ratio, 4)}
        for key, _, _ in RECDEF:
            t, n = targets[key]
            row["cov_" + key] = (float((t & plan).sum()) / n) if n else float("nan")
            row["n_" + key] = n
        rows.append(row)

    if i % 40 == 0:
        print("   ...%3d / %d" % (i, len(usable)))

csv_path = os.path.join(OUT, "coverage_v2.csv")
with open(csv_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\n  written: %s   (%d rows)" % (csv_path, len(rows)))


def table(subset_rows, title, plans):
    """Print one results table over the given rows."""
    print("\n" + LINE)
    print("  " + title)
    print(LINE + "\n")

    by = {}
    for r in subset_rows:
        by.setdefault(r["plan"], {})[r["subject"]] = r

    if REFPLAN not in by:
        print("  reference plan absent, table skipped")
        return

    print("  %-16s %5s %9s %9s %9s %9s %10s" %
          ("PLAN", "n", "ENH", "ENH+NEC", "FULL", "VOL", "p (ENH)"))
    print("  " + "-" * 74)

    for p in plans:
        if p not in by:
            continue
        shared = sorted(set(by[p]) & set(by[REFPLAN]))
        if not shared:
            continue
        cov = {k: np.array([by[p][s]["cov_" + k] for s in shared])
               for k, _, _ in RECDEF}
        vol = np.array([by[p][s]["vol_ratio"] for s in shared])

        if p == REFPLAN:
            ptxt = "-"
        else:
            a = cov["enh"]
            b = np.array([by[REFPLAN][s]["cov_enh"] for s in shared])
            d = a - b
            if np.allclose(d, 0):
                ptxt = "1.000"
            else:
                try:
                    ptxt = "%.4f" % stats.wilcoxon(a, b).pvalue
                except Exception:
                    ptxt = "n/a"

        print("  %-16s %5d %8.1f%% %8.1f%% %8.1f%% %9.3f %10s" %
              (p, len(shared), 100 * cov["enh"].mean(),
               100 * cov["enh_nec"].mean(), 100 * cov["full"].mean(),
               vol.mean(), ptxt))

    print("\n  Paired difference against %s, enhancing coverage" % REFPLAN)
    print("  %-16s %5s %12s %22s %10s" %
          ("PLAN", "n", "MEAN DIFF", "95% CI", "BETTER"))
    print("  " + "-" * 70)
    for p in plans:
        if p == REFPLAN or p not in by:
            continue
        shared = sorted(set(by[p]) & set(by[REFPLAN]))
        if len(shared) < 3:
            continue
        a = np.array([by[p][s]["cov_enh"] for s in shared])
        b = np.array([by[REFPLAN][s]["cov_enh"] for s in shared])
        d = 100 * (a - b)
        lo, hi = boot_ci(d)
        print("  %-16s %5d %11.2f  [%+7.2f, %+7.2f] %9.0f%%" %
              (p, len(shared), d.mean(), lo, hi, 100 * (d > 0).mean()))
    print("\n  BETTER is the share of subjects where the plan beats the")
    print("  standard plan. A mean gain carried by a minority is not the")
    print("  same result as a gain shared by most subjects.")


table(rows, "RESULTS : all usable subjects", PLANS)

by_sub = {}
for r in rows:
    by_sub.setdefault(r["subject"], set()).add(r["plan"])
common = {s for s, ps in by_sub.items() if set(PLANS) <= ps}
print("\n  subjects having every plan:", len(common))
if common:
    table([r for r in rows if r["subject"] in common],
          "RESULTS : common subset, every plan present", PLANS)

print("\n" + LINE)
print("  BY COHORT, enhancing coverage")
print(LINE + "\n")
print("  %-10s %6s " % ("COHORT", "n") +
      " ".join("%12s" % p.replace("_plan", "") for p in PLANS))
print("  " + "-" * 76)
for c in sorted({r["cohort"] for r in rows}):
    cr = [r for r in rows if r["cohort"] == c]
    n = len({r["subject"] for r in cr})
    cells = []
    for p in PLANS:
        v = [r["cov_enh"] for r in cr if r["plan"] == p]
        cells.append("%11.1f%%" % (100 * np.mean(v)) if v else "%12s" % "-")
    print("  %-10s %6d " % (c, n) + " ".join(cells))
print("\n  Cohort differences of this size mean the headline numbers depend")
print("  on case mix as much as on method, and must be reported this way.")

print("\n" + LINE)
print("  FIGURE")
print(LINE + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

by = {}
for r in rows:
    by.setdefault(r["plan"], {})[r["subject"]] = r

order = [p for p in PLANS if p in by]
data, labels = [], []
for p in order:
    shared = sorted(set(by[p]) & set(by[REFPLAN]))
    data.append([100 * by[p][s]["cov_enh"] for s in shared])
    labels.append("%s\nn=%d" % (p.replace("_plan", ""), len(shared)))

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.boxplot(data, labels=labels, showmeans=True)
if REFPLAN in order:
    ref_mean = np.mean(data[order.index(REFPLAN)])
    ax.axhline(ref_mean, color="crimson", ls="--", lw=1,
               label="%s mean = %.1f%%" % (REFPLAN.replace("_plan", ""), ref_mean))
    ax.legend(loc="lower right", fontsize=9)
ax.set_ylabel("enhancing recurrence coverage (%)")
ax.set_title("Per-subject coverage, corrupt plans excluded, brain mask applied")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
png = os.path.join(OUT, "baseline_v2.png")
plt.savefig(png, dpi=120)
plt.close(fig)
print("  saved:", png)

print("\n" + LINE)
print("  DONE")
print(LINE)
print("""
  New outputs
    results\\coverage_v2.csv      per subject and plan, three definitions
    results\\exclusions.csv       every excluded subject and plan, with reason
    results\\baseline_v2.png      per-subject distribution

  coverage_all.csv from 06 was not overwritten.
""")