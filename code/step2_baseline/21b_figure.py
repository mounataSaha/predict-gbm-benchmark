# -*- coding: utf-8 -*-
"""
21b_figure.py

Draws the baseline figure from coverage_v2.csv.

Separated from 21_baseline.py because matplotlib 3.9 renamed the boxplot
argument "labels" to "tick_labels", which crashed the figure step after the
analysis had already finished. Reading the CSV avoids repeating the ten
minute computation.
"""

import os
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = r"D:\brain_tumor_project\results"
CSV = os.path.join(OUT, "coverage_v2.csv")

PLANS = ["standard_plan", "unet_plan", "sbtc_plan", "lmi_plan",
         "gliodil_plan", "pinngbm_plan", "gliomap_plan"]
REFPLAN = "standard_plan"

rows = list(csv.DictReader(open(CSV, newline="")))
print("rows read:", len(rows))

by = {}
for r in rows:
    by.setdefault(r["plan"], {})[r["subject"]] = float(r["cov_enh"])

order = [p for p in PLANS if p in by]
data, labels = [], []
for p in order:
    shared = sorted(set(by[p]) & set(by[REFPLAN]))
    data.append([100 * by[p][s] for s in shared])
    labels.append("%s\nn=%d" % (p.replace("_plan", ""), len(shared)))

fig, ax = plt.subplots(figsize=(11, 5.5))

# matplotlib renamed this argument in 3.9; support both.
try:
    ax.boxplot(data, tick_labels=labels, showmeans=True)
except TypeError:
    ax.boxplot(data, labels=labels, showmeans=True)

ref_mean = float(np.mean(data[order.index(REFPLAN)]))
ax.axhline(ref_mean, color="crimson", ls="--", lw=1,
           label="standard mean = %.1f%%" % ref_mean)
ax.legend(loc="lower right", fontsize=9)
ax.set_ylabel("enhancing recurrence coverage (%)")
ax.set_title("Per-subject coverage, corrupt plans excluded, brain mask applied")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()

png = os.path.join(OUT, "baseline_v2.png")
plt.savefig(png, dpi=120)
plt.close(fig)
print("saved:", png)

# Second panel: how the per-subject difference against the standard plan is
# distributed. The mean difference is small while the spread is wide, and
# that is the point reviewers will look for.
fig, ax = plt.subplots(figsize=(11, 5.5))
dd, ll = [], []
for p in order:
    if p == REFPLAN:
        continue
    shared = sorted(set(by[p]) & set(by[REFPLAN]))
    d = np.array([100 * (by[p][s] - by[REFPLAN][s]) for s in shared])
    dd.append(d)
    ll.append("%s\n%+.1f pp\nbetter %.0f%%"
              % (p.replace("_plan", ""), d.mean(), 100 * (d > 0).mean()))

try:
    ax.boxplot(dd, tick_labels=ll, showmeans=True)
except TypeError:
    ax.boxplot(dd, labels=ll, showmeans=True)

ax.axhline(0, color="crimson", ls="--", lw=1)
ax.set_ylabel("coverage minus standard plan (percentage points)")
ax.set_title("Per-subject difference against the uniform 15 mm margin")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()

png2 = os.path.join(OUT, "baseline_v2_diff.png")
plt.savefig(png2, dpi=120)
plt.close(fig)
print("saved:", png2)