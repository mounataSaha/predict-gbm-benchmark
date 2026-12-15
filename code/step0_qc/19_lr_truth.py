# -*- coding: utf-8 -*-
"""
19_lr_truth.py

Determines, definitively, which end of the voxel index axis is the
anatomical left hemisphere in SRI24 space, and therefore in the
PREDICT-GBM patient volumes.

Five attempts to settle this by image similarity have failed. The brain is
too close to mirror symmetric for correlation, mutual information or brain
mask Dice to separate the two orientations; in the last attempt the Dice
values were identical to four decimal places in both directions.

The SRI24 distribution includes a labelled parcellation in which cortical
and subcortical structures are named per hemisphere. Reading the side out of
those names requires no similarity metric and no assumption, so it settles
the question outright.

This script inspects the extracted label package, prints any lookup table it
finds, and reports the centre of mass along the first voxel axis for every
label. Read-only.
"""

import os
import glob

import numpy as np
import nibabel as nib

ROOT = r"D:\brain_tumor_project\atlas\sri24_labels"
LINE = "=" * 72

print(LINE)
print("  CONTENTS OF", ROOT)
print(LINE + "\n")

if not os.path.isdir(ROOT):
    print("  [X] folder not found. Extract sri24_labels_nifti.zip there first.")
    raise SystemExit(1)

allf = []
for dp, _, fns in os.walk(ROOT):
    for fn in sorted(fns):
        allf.append(os.path.join(dp, fn))

for f in allf:
    print("   %9d  %s" % (os.path.getsize(f), os.path.relpath(f, ROOT)))

# Any plain-text file in this package is a label lookup table.
print("\n" + LINE)
print("  LOOKUP TABLES")
print(LINE)

texts = [f for f in allf
         if os.path.splitext(f)[1].lower() in (".txt", ".csv", ".lut", ".tsv", "")]
texts = [f for f in texts if os.path.getsize(f) < 200000]

if not texts:
    print("\n  none found")
for f in texts:
    print("\n  --- %s ---" % os.path.relpath(f, ROOT))
    try:
        with open(f, "r", errors="replace") as fh:
            lines = fh.read().splitlines()
        for ln in lines[:60]:
            print("   ", ln)
        if len(lines) > 60:
            print("    ... %d more lines" % (len(lines) - 60))
    except Exception as e:
        print("    could not read:", e)

# Centre of mass along axis 0 for every label value.
print("\n" + LINE)
print("  LABEL POSITIONS ALONG THE FIRST VOXEL AXIS")
print(LINE)

vols = [f for f in allf
        if f.lower().endswith(".nii") or f.lower().endswith(".nii.gz")]

for f in vols:
    img = nib.load(f)
    arr = np.squeeze(np.asanyarray(img.dataobj))
    if arr.ndim != 3:
        continue
    vals = np.unique(arr)
    vals = vals[vals != 0]
    print("\n  --- %s" % os.path.relpath(f, ROOT))
    print("      shape %s   header x direction %+.0f   %d labels"
          % (arr.shape, img.affine[0, 0], vals.size))
    if vals.size == 0 or vals.size > 200:
        print("      not a label map, skipped")
        continue

    mid = (arr.shape[0] - 1) / 2.0
    lo, hi = [], []
    print("      %8s %10s %10s %8s" % ("LABEL", "VOXELS", "MEAN i", "SIDE"))
    for v in vals:
        m = arr == v
        n = int(m.sum())
        ci = float(np.argwhere(m)[:, 0].mean())
        side = "low i" if ci < mid else "high i"
        (lo if ci < mid else hi).append(int(v))
        if vals.size <= 60:
            print("      %8d %10d %10.1f %8s" % (v, n, ci, side))
    if vals.size > 60:
        print("      (too many to list individually)")
    print("      labels on the low-i side  : %d" % len(lo))
    print("      labels on the high-i side : %d" % len(hi))
    print("      low-i label values  :", lo[:40])
    print("      high-i label values :", hi[:40])

print("\n" + LINE)
print("  DONE. Send the whole output.")
print(LINE)