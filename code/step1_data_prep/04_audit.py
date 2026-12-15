import os, glob
from collections import Counter
import numpy as np
import nibabel as nib

DATA = r"D:\brain_tumor_project\predict_gbm"
EXPECTED = ["t1c_bet_normalized.nii.gz", "flair_bet_normalized.nii.gz", "t1c_bet_mask.nii.gz",
            "t1c_warped_longitudinal.nii.gz", "tumor_seg.nii.gz", "recurrence_preop.nii.gz",
            "wm_pbmap.nii.gz", "gm_pbmap.nii.gz", "csf_pbmap.nii.gz", "standard_plan.nii.gz",
            "unet_pred.nii.gz", "unet_plan.nii.gz", "sbtc_pred.nii.gz", "sbtc_plan.nii.gz",
            "lmi_pred.nii.gz", "lmi_plan.nii.gz", "gliodil_pred.nii.gz", "gliodil_plan.nii.gz",
            "gliomap_pred.nii.gz", "gliomap_plan.nii.gz", "pinngbm_pred.nii.gz", "pinngbm_plan.nii.gz"]

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))
print("Total subjects:", len(subs))

cohort = Counter(os.path.basename(s).rsplit("-", 1)[0].rsplit("_", 1)[0] for s in subs)
print("Cohorts:", dict(cohort))

missing, shapes, bad = Counter(), Counter(), []
for s in subs:
    files = set(os.listdir(s))
    miss = [f for f in EXPECTED if f not in files]
    for m in miss:
        missing[m] += 1
    if miss:
        bad.append((os.path.basename(s), miss))
    try:
        shapes[nib.load(os.path.join(s, "t1c_bet_normalized.nii.gz")).shape] += 1
    except Exception as e:
        print("LOAD FAIL:", os.path.basename(s), e)

print("\nShapes found:", dict(shapes))
print("Subjects with missing files:", len(bad))
print("Missing counts:", missing.most_common(10))
for name, miss in bad[:10]:
    print("  ", name, "->", miss)

print("\nLabel check (first 3 subjects):")
for s in subs[:3]:
    r = nib.load(os.path.join(s, "recurrence_preop.nii.gz")).get_fdata()
    t = nib.load(os.path.join(s, "tumor_seg.nii.gz")).get_fdata()
    p = nib.load(os.path.join(s, "standard_plan.nii.gz")).get_fdata()
    print("  ", os.path.basename(s),
          "| recurrence:", np.unique(r).astype(int),
          "| tumor:", np.unique(t).astype(int),
          "| plan vox:", int((p > 0).sum()))