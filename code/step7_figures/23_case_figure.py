# -*- coding: utf-8 -*-
"""
23_case_figure.py

Replaces 07_view.py.

Two defects in 07_view.py
-------------------------
  1. It used subs[0], which is Patient-001, one of the eight subjects
     excluded from the analysis because it has no enhancing recurrence. The
     figure therefore showed a case the results do not contain.
  2. It drew the whole recurrence volume as one overlay labelled
     "recurrence". That volume includes label 4, the resection cavity, which
     is surgical and not tumour.

This script picks its subjects from coverage_v2.csv, so only analysed cases
can appear, and separates the labels. It draws two rows: a typical case
where the uniform margin already works, and a failure case where it does
not. The failure row is the one the method is aimed at.

Image orientation is annotated. Script 22 established from the SRI24 LPBA40
parcellation that a high voxel index is the left hemisphere; after the
np.rot90 used for display the high-index side is on the right of the figure,
so the right of each panel is the patient's left.
"""

import os
import csv

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = r"D:\brain_tumor_project"
DATA = os.path.join(PROJ, "predict_gbm")
OUT = os.path.join(PROJ, "results")
CSV = os.path.join(OUT, "coverage_v2.csv")

LINE = "=" * 72


def load(p):
    return np.squeeze(np.asanyarray(nib.load(p).dataobj)).astype(np.float32)


print(LINE)
print("  PICKING CASES FROM coverage_v2.csv")
print(LINE + "\n")

if not os.path.exists(CSV):
    print("  [X] not found:", CSV, " run 21_baseline.py first")
    raise SystemExit(1)

rows = list(csv.DictReader(open(CSV, newline="")))
std = {r["subject"]: (float(r["cov_enh"]), int(r["n_enh"]), r["cohort"])
       for r in rows if r["plan"] == "standard_plan"}
print("  subjects with a standard plan :", len(std))

# A typical case: coverage near the median, and a recurrence large enough
# to be visible on a single slice.
big = {s: v for s, v in std.items() if v[1] > 3000}
med = float(np.median([v[0] for v in big.values()]))
typical = min(big, key=lambda s: abs(big[s][0] - med))

# A failure case: the lowest coverage among the same large-recurrence cases.
failure = min(big, key=lambda s: big[s][0])

print("  typical case : %-16s coverage %.1f%%  cohort %s"
      % (typical, 100 * std[typical][0], std[typical][2]))
print("  failure case : %-16s coverage %.1f%%  cohort %s"
      % (failure, 100 * std[failure][0], std[failure][2]))

print("\n" + LINE)
print("  DRAWING")
print(LINE + "\n")

COLS = [("T1c after contrast", None, None),
        ("pre-operative tumour", "tumour", "autumn"),
        ("enhancing recurrence", "enh", "cool"),
        ("resection cavity", "cav", "winter"),
        ("uniform 15 mm plan", "plan", "spring")]

fig, ax = plt.subplots(2, len(COLS), figsize=(4.0 * len(COLS), 8.6))

for r, (sub, tag) in enumerate([(typical, "typical"), (failure, "failure")]):
    d = os.path.join(DATA, sub)
    t1c = load(os.path.join(d, "t1c_bet_normalized.nii.gz"))
    tum = load(os.path.join(d, "tumor_seg.nii.gz"))
    rec = load(os.path.join(d, "recurrence_preop.nii.gz"))
    plan = load(os.path.join(d, "standard_plan.nii.gz"))

    enh = (rec == 3).astype(float)
    cav = (rec == 4).astype(float)
    z = int(np.argmax(enh.sum(axis=(0, 1))))

    layers = {"tumour": (tum > 0).astype(float),
              "enh": enh,
              "cav": cav,
              "plan": (plan > 0).astype(float)}

    cov = 100 * std[sub][0]
    print("  %-8s %-16s z=%3d   enhancing %6d vox   coverage %5.1f%%"
          % (tag, sub, z, int(enh.sum()), cov))

    for c, (title, key, cmap) in enumerate(COLS):
        a = ax[r, c]
        a.imshow(np.rot90(t1c[:, :, z]), cmap="gray")
        if key is not None:
            m = np.rot90(layers[key][:, :, z])
            alpha = 0.35 if key == "plan" else 0.65
            a.imshow(np.ma.masked_where(m == 0, m), cmap=cmap, alpha=alpha)
        a.axis("off")
        if r == 0:
            a.set_title(title, fontsize=11)
        if c == 0:
            a.text(-0.04, 0.5, "%s\n%s\ncoverage %.0f%%" % (tag.upper(), sub, cov),
                   transform=a.transAxes, rotation=90, va="center", ha="center",
                   fontsize=10)
        # Anatomical sides. High voxel index is the left hemisphere, and
        # after np.rot90 the high-index side is drawn on the right.
        a.text(0.02, 0.04, "R", color="yellow", fontsize=11,
               transform=a.transAxes)
        a.text(0.95, 0.04, "L", color="yellow", fontsize=11,
               transform=a.transAxes)

fig.suptitle("Uniform 15 mm margin: a case where it works, and a case where it does not",
             fontsize=13)
plt.tight_layout(rect=[0.01, 0, 1, 0.96])

png = os.path.join(OUT, "case_figure.png")
plt.savefig(png, dpi=130)
plt.close(fig)
print("\n  saved:", png)

print("\n" + LINE)
print("  DONE")
print(LINE)
print("""
  The failure row is the point of the paper. The recurrence there lies
  outside a margin drawn equally in every direction, which is what a
  tract-guided target is meant to recover.
""")