# -*- coding: utf-8 -*-
"""
22_warp_tracts.py

Warps the HCP-1065 tract atlas into SRI24 space, the reference space of
PREDICT-GBM. Replaces 08_reference.py, 09_register.py, 10_register_fine.py
and 11_warp_tracts.py.

Orientation
-----------
Script 20 established from the SRI24 LPBA40 parcellation that a HIGH voxel
index is the LEFT hemisphere in SRI24, agreeing on all 27 paired structures.
That is re-derived here so the script is self-checking.

Rather than mirroring arrays by hand, the SRI24 target is written with the
affine that correctly describes it, x decreasing with the voxel index. The
MNI152 image already carries a correct affine from TemplateFlow. ANTs then
registers them in world space and the left-right correspondence follows
automatically, with no manual flip anywhere in the pipeline.

Intensities are kept raw and non-negative, and images are read from disk,
matching the inputs under which 10_register_fine.py succeeded.

Writes to tracts_sri24. Nothing from scripts 01 to 12c is overwritten.
"""

import os
import glob
import shutil
import time

import numpy as np
import nibabel as nib
import ants

PROJ = r"D:\brain_tumor_project"
DATA = os.path.join(PROJ, "predict_gbm")
OUT = os.path.join(PROJ, "results")
ATLAS = os.path.join(PROJ, "atlas")
LABELS = os.path.join(ATLAS, "sri24_labels")
TRACTS = os.path.join(ATLAS, "hcp1065_prob")
XF = os.path.join(PROJ, "transforms_sri24")
DST = os.path.join(PROJ, "tracts_sri24")
TMP = os.path.join(PROJ, "tmp_reg")

for d in (OUT, XF, DST, TMP):
    os.makedirs(d, exist_ok=True)

LINE = "=" * 72


def arr_of(p):
    return np.squeeze(np.asanyarray(nib.load(p).dataobj)).astype(np.float32)


def mean_i(a, thr=0.05):
    m = a > thr
    if m.sum() == 0:
        return None
    w = a[m]
    return float((np.argwhere(m)[:, 0] * w).sum() / w.sum())


# ----------------------------------------------------------------------
print(LINE)
print("  STEP 1 : left-right from the LPBA40 parcellation")
print(LINE + "\n")

lp = glob.glob(os.path.join(LABELS, "**", "lpba40.nii*"), recursive=True)
if not lp:
    print("  [X] lpba40.nii not found under", LABELS)
    raise SystemExit(1)
lab = np.squeeze(np.asanyarray(nib.load(lp[0]).dataobj)).astype(np.int32)

li, ri = [], []
for v in range(21, 167, 2):
    ml, mr = lab == v, lab == (v + 1)
    if ml.sum() < 100 or mr.sum() < 100:
        continue
    li.append(np.argwhere(ml)[:, 0].mean())
    ri.append(np.argwhere(mr)[:, 0].mean())
li, ri = np.array(li), np.array(ri)
agree = int((li > ri).sum())
print("  paired structures : %d" % li.size)
print("  left at the higher index in %d of %d" % (agree, li.size))

if agree == li.size:
    LEFT_IS_HIGH = True
elif agree == 0:
    LEFT_IS_HIGH = False
else:
    print("  [X] parcellation not self-consistent")
    raise SystemExit(1)
print("\n  >>> in SRI24 a %s index is LEFT" % ("HIGH" if LEFT_IS_HIGH else "LOW"))

# ----------------------------------------------------------------------
print("\n" + LINE)
print("  STEP 2 : SRI24 target with a correct affine")
print(LINE + "\n")

spgr = arr_of(os.path.join(ATLAS, "sri24", "spgr.nii"))
tissue = np.zeros_like(spgr)
n_tis = 0
for n in ["pbmap_GM.nii", "pbmap_WM.nii", "pbmap_CSF.nii"]:
    p = os.path.join(ATLAS, "sri24", n)
    if os.path.exists(p):
        t = arr_of(p)
        if t.max() > 1.5:
            t = t / 255.0
        tissue += t
        n_tis += 1
mask = tissue > 0.5 if n_tis == 3 else spgr > 0.10 * spgr.max()
brain = np.where(mask, spgr, 0.0).astype(np.float32)
print("  brain mask : %d voxels" % mask.sum())
print("  intensity  : %.1f to %.1f  (raw, non-negative)" % (brain.min(), brain.max()))

# x decreases as the voxel index increases, so that a high index is Left,
# and the volume is centred on the origin.
sx = -1.0 if LEFT_IS_HIGH else 1.0
aff = np.eye(4)
aff[0, 0] = sx
aff[0, 3] = -sx * (brain.shape[0] - 1) / 2.0
aff[1, 3] = -(brain.shape[1] - 1) / 2.0
aff[2, 3] = -(brain.shape[2] - 1) / 2.0
print("  affine x direction %+.0f, origin x %+.1f" % (aff[0, 0], aff[0, 3]))

fixed_p = os.path.join(TMP, "sri24_target.nii.gz")
nib.save(nib.Nifti1Image(brain, aff), fixed_p)

mni_p = os.path.join(OUT, "mni_brain.nii.gz")
if not os.path.exists(mni_p):
    print("  [X] not found:", mni_p, " run 09_register.py once to create it")
    raise SystemExit(1)

fixed = ants.image_read(fixed_p)
moving = ants.image_read(mni_p)
print("  fixed  %s  spacing %s" % (fixed.shape, fixed.spacing))
print("  moving %s  spacing %s" % (moving.shape, moving.spacing))

# ----------------------------------------------------------------------
print("\n" + LINE)
print("  STEP 3 : registration")
print(LINE + "\n")

reg = None
for kind, kw in [("SyN, fine", dict(type_of_transform="SyN",
                                    aff_iterations=(2100, 1200, 1200, 100),
                                    reg_iterations=(100, 70, 50, 20))),
                 ("SyN, defaults", dict(type_of_transform="SyN")),
                 ("SyNRA", dict(type_of_transform="SyNRA")),
                 ("antsRegistrationSyNQuick[s]",
                  dict(type_of_transform="antsRegistrationSyNQuick[s]")),
                 ("Affine only", dict(type_of_transform="Affine"))]:
    print("  trying %s ..." % kind)
    t0 = time.time()
    try:
        reg = ants.registration(fixed=fixed, moving=moving, verbose=False, **kw)
        print("    succeeded in %.0f s" % (time.time() - t0))
        USED = kind
        break
    except Exception as e:
        print("    failed:", e)

if reg is None:
    print("\n  [X] every registration variant failed. Send this output.")
    raise SystemExit(1)

w_arr = reg["warpedmovout"].numpy()
a, b = mask, np.abs(w_arr) > 1e-6
print("\n  used            : %s" % USED)
print("  brain mask Dice : %.4f" % (2.0 * (a & b).sum() / (a.sum() + b.sum())))

for f in glob.glob(os.path.join(XF, "fwd_*")):
    os.remove(f)
saved = []
for i, t in enumerate(reg["fwdtransforms"]):
    d = os.path.join(XF, "fwd_%d_%s" % (i, os.path.basename(t)))
    shutil.copy2(t, d)
    saved.append(d)
print("  transforms:")
for s in saved:
    print("   ", os.path.basename(s))

nib.save(nib.Nifti1Image(w_arr.astype(np.float32), aff),
         os.path.join(OUT, "mni_warped_to_sri24.nii.gz"))

try:
    jac = ants.create_jacobian_determinant_image(fixed, saved[0], False)
    j = jac.numpy()[mask]
    print("  Jacobian: min %.3f  max %.3f  non-positive %d"
          % (j.min(), j.max(), int((j <= 0).sum())))
except Exception as e:
    print("  [!] Jacobian check skipped:", e)

# ----------------------------------------------------------------------
print("\n" + LINE)
print("  STEP 4 : warp the tracts")
print(LINE + "\n")

# The deformation field goes before the affine. Exclude any inverse field,
# which a plain substring test for "Warp" would otherwise pick up.
tx = [t for t in saved
      if "Warp" in os.path.basename(t) and "Inverse" not in os.path.basename(t)]
tx += [t for t in saved if "GenericAffine" in os.path.basename(t)]

files = sorted(glob.glob(os.path.join(TRACTS, "*.nii.gz")))
print("  tracts :", len(files))

t0 = time.time()
summary = np.zeros(brain.shape, np.float32)
cen = {}
lo, hi = 1e9, -1e9

for i, p in enumerate(files, 1):
    name = os.path.basename(p).replace(".nii.gz", "")
    mov = ants.image_read(p)
    w = ants.apply_transforms(fixed=fixed, moving=mov, transformlist=tx,
                              interpolator="linear")
    a3 = np.clip(w.numpy().astype(np.float32), 0.0, None)
    lo, hi = min(lo, float(a3.min())), max(hi, float(a3.max()))
    nib.save(nib.Nifti1Image(a3, aff), os.path.join(DST, name + ".nii.gz"))
    summary = np.maximum(summary, a3)
    cen[name] = mean_i(a3)
    if i % 16 == 0:
        print("   ...%3d / %d  (%.0f s)" % (i, len(files), time.time() - t0))

print("\n  wrote %d tracts in %.0f s" % (len(files), time.time() - t0))
print("  value range : %.3f to %.3f" % (lo, hi))
nib.save(nib.Nifti1Image(summary, aff), os.path.join(OUT, "tract_max_sri24.nii.gz"))

# ----------------------------------------------------------------------
print("\n" + LINE)
print("  STEP 5 : verify")
print(LINE + "\n")

n, ok = 0, 0
print("  %-30s %9s %9s %8s" % ("TRACT", "L index", "R index", "RESULT"))
print("  " + "-" * 60)
for name in sorted(cen):
    if not name.endswith("_L"):
        continue
    rn = name[:-2] + "_R"
    if rn not in cen or cen[name] is None or cen[rn] is None:
        continue
    good = (cen[name] > cen[rn]) if LEFT_IS_HIGH else (cen[name] < cen[rn])
    n += 1
    ok += int(good)
    if n <= 10:
        print("  %-30s %9.1f %9.1f %8s"
              % (name[:-2], cen[name], cen[rn], "ok" if good else "WRONG"))
if n > 10:
    print("  ... %d more pairs" % (n - 10))

print("\n  pairs checked : %d\n  correct       : %d" % (n, ok))
if n and ok == n:
    print("\n  >>> VERIFIED. tracts_sri24 is safe to use.")
else:
    print("\n  [X] %d of %d on the wrong side. Do not use tracts_sri24." % (n - ok, n))

# ----------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

print("\n  figures")

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for k, (nm, f) in enumerate([
        ("axial", lambda v: np.rot90(v[:, :, v.shape[2] // 2])),
        ("coronal", lambda v: np.rot90(v[:, v.shape[1] // 2, :])),
        ("sagittal", lambda v: np.rot90(v[v.shape[0] // 2, :, :]))]):
    base, ov = f(brain), f(w_arr)
    ax[k].imshow(base, cmap="gray")
    g = np.hypot(ndimage.sobel(ov, 0), ndimage.sobel(ov, 1))
    nz = g[g > 0]
    e = (g > np.percentile(nz, 92)).astype(float) if nz.size else g
    ax[k].imshow(np.ma.masked_where(e == 0, e), cmap="autumn", alpha=0.9)
    ax[k].set_title(nm + "  (red = MNI edges on SRI24)")
    ax[k].axis("off")
plt.tight_layout()
p1 = os.path.join(OUT, "sri24_registration_qc.png")
plt.savefig(p1, dpi=120)
plt.close(fig)
print("   ", p1)

pair = None
for key in ["Corticospinal", "Arcuate", "Cingulum"]:
    for lf in sorted(glob.glob(os.path.join(DST, "*%s*_L.nii.gz" % key))):
        if os.path.exists(lf[:-9] + "_R.nii.gz"):
            pair = (lf, lf[:-9] + "_R.nii.gz")
            break
    if pair:
        break

if pair:
    lf, rf = pair
    nm = os.path.basename(lf).replace("_L.nii.gz", "")
    L, R = arr_of(lf), arr_of(rf)
    z = int(np.argmax((L + R).sum(axis=(0, 1))))
    hs = "LEFT" if LEFT_IS_HIGH else "RIGHT"
    ls = "RIGHT" if LEFT_IS_HIGH else "LEFT"
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.imshow(np.rot90(brain[:, :, z]), cmap="gray")
    ml, mr = np.rot90(L[:, :, z]), np.rot90(R[:, :, z])
    ax.imshow(np.ma.masked_where(ml <= 0.05, ml), cmap="autumn", alpha=0.85)
    ax.imshow(np.ma.masked_where(mr <= 0.05, mr), cmap="winter", alpha=0.85)
    ax.set_title("%s  z=%d\nred = atlas _L,  blue = atlas _R" % (nm, z))
    ax.text(0.02, 0.5, "i = 0\n" + ls, color="yellow", fontsize=12,
            transform=ax.transAxes, va="center")
    ax.text(0.98, 0.5, "i = max\n" + hs, color="yellow", fontsize=12,
            transform=ax.transAxes, va="center", ha="right")
    ax.axis("off")
    plt.tight_layout()
    p2 = os.path.join(OUT, "sri24_orientation_qc.png")
    plt.savefig(p2, dpi=120)
    plt.close(fig)
    print("   ", p2)

print("\n" + LINE)
print("  DONE")
print(LINE)