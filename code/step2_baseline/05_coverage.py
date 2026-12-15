import os, glob
import numpy as np
import nibabel as nib

DATA = r"D:\brain_tumor_project\predict_gbm"
PLANS = ["standard_plan", "unet_plan", "sbtc_plan", "lmi_plan", "gliodil_plan", "pinngbm_plan"]

def load(p):
    return np.asanyarray(nib.load(p).dataobj)

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))[:20]
cover = {p: [] for p in PLANS}
vols = {p: [] for p in PLANS}
used = 0

for s in subs:
    rec = load(os.path.join(s, "recurrence_preop.nii.gz"))
    target = (rec == 3)
    n = int(target.sum())
    if n == 0:
        continue
    used += 1
    for p in PLANS:
        f = os.path.join(s, p + ".nii.gz")
        if not os.path.exists(f):
            continue
        plan = load(f) > 0
        cover[p].append(int((target & plan).sum()) / n)
        vols[p].append(int(plan.sum()))

print("Subjects with enhancing recurrence:", used, "of", len(subs))
print("\n%-16s %9s %6s %12s" % ("PLAN", "COVERAGE", "n", "MEAN VOXELS"))
for p in PLANS:
    if cover[p]:
        print("%-16s %8.1f%% %6d %12.0f" % (p, 100 * np.mean(cover[p]), len(cover[p]), np.mean(vols[p])))