# -*- coding: utf-8 -*-
"""
12c_check.py  -  JACHAI ONLY.
  A. L/R chudanto: MNI jemon ache vs x-ulto, kon ta beshi mile
  B. Nosto plan file gulo kon subject-er
"""

import os, glob
import numpy as np
import nibabel as nib
import ants

DATA = r"D:\brain_tumor_project\predict_gbm"
OUT  = r"D:\brain_tumor_project\results"
REF  = os.path.join(OUT, "patient_reference.nii.gz")
MNI  = os.path.join(OUT, "mni_brain.nii.gz")

LINE = "=" * 68

print(LINE)
print("  A.  L/R CHUDANTO JACHAI")
print(LINE + "\n")

if not os.path.exists(MNI):
    print("  [!] pawa jayni:", MNI)
elif not os.path.exists(REF):
    print("  [!] pawa jayni:", REF)
else:
    fixed = ants.image_read(REF)
    mni   = ants.image_read(MNI)
    print("  reference:", fixed.shape)
    print("  mni      :", mni.shape)

    a = mni.numpy()
    mni_flip = ants.from_numpy(np.ascontiguousarray(a[::-1, :, :]),
                               origin=mni.origin, spacing=mni.spacing,
                               direction=mni.direction)

    res = {}
    for tag, mov in [("jemon ache", mni), ("x ULTO", mni_flip)]:
        print("\n  ---", tag, "--- registration cholche (~1 min)")
        r = ants.registration(fixed=fixed, moving=mov,
                              type_of_transform="Affine", verbose=False)
        w = r["warpedmovout"]
        mi = ants.image_mutual_information(fixed, w)
        f = fixed.numpy(); g = w.numpy()
        m = (f > 0) & (g > 0)
        x = f[m] - f[m].mean(); y = g[m] - g[m].mean()
        cc = float((x*y).sum() / np.sqrt((x*x).sum() * (y*y).sum()))
        res[tag] = (mi, cc)
        print("      mutual information : %+.5f   (joto RINATTOK toto valo)" % mi)
        print("      correlation        : %+.5f   (joto BESHI toto valo)" % cc)

    print("\n  " + "-" * 60)
    mi_a, cc_a = res["jemon ache"]
    mi_b, cc_b = res["x ULTO"]
    v_mi = "jemon ache" if mi_a < mi_b else "x ULTO"
    v_cc = "jemon ache" if cc_a > cc_b else "x ULTO"
    print("  MI bolche          :", v_mi)
    print("  correlation bolche :", v_cc)
    print("  MI-r parthokko     : %.5f" % abs(mi_a - mi_b))
    print()
    if v_mi == v_cc == "jemon ache":
        print("  >>> RAY:  tract gulo THIK ache. 11_warp_tracts abar lage na.")
    elif v_mi == v_cc == "x ULTO":
        print("  >>> RAY:  ULTO. Reference x-ulto kore registration + warp")
        print("            abar chalate hobe. Ami code dibo.")
    else:
        print("  >>> Duto metric alada kotha bolche - parthokko khub choto.")
        print("      Puro output ta amake dao, onno upay dekhbo.")

print("\n" + LINE)
print("  B.  NOSTO PLAN FILE")
print(LINE + "\n")

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))
bad_big, bad_empty = [], []

for s in subs:
    nm = os.path.basename(s)
    f0 = os.path.join(s, "standard_plan.nii.gz")
    if not os.path.exists(f0):
        continue
    v0 = int((np.asanyarray(nib.load(f0).dataobj) > 0).sum())
    if v0 == 0:
        continue
    for p in ["gliodil_plan", "lmi_plan", "gliomap_plan", "unet_plan",
              "sbtc_plan", "pinngbm_plan"]:
        f = os.path.join(s, p + ".nii.gz")
        if not os.path.exists(f):
            continue
        v = int((np.asanyarray(nib.load(f).dataobj) > 0).sum())
        r = v / v0
        if r > 1.10:
            bad_big.append((nm, p, r, v))
        if v == 0:
            bad_empty.append((nm, p))

print("  VOLUME BESHI (ratio > 1.10):", len(bad_big))
for nm, p, r, v in sorted(bad_big, key=lambda x: -x[2]):
    print("    %-18s %-16s ratio=%9.2f  vox=%d" % (nm, p, r, v))

print("\n  KHALI PLAN (0 voxel):", len(bad_empty))
for nm, p in bad_empty:
    print("    %-18s %s" % (nm, p))

print("\n  >>> Ei subject gulo 06_coverage_all-e baad dite hobe,")
print("      ba alada kore report korte hobe.")

print("\n" + LINE)
print("  SHESH. Output ta pathao.")
print(LINE)