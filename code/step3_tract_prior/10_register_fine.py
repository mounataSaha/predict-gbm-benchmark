import os, shutil
import numpy as np
import nibabel as nib
import ants
from scipy import ndimage

OUT = r"D:\brain_tumor_project\results"
XF = r"D:\brain_tumor_project\transforms_fine"
os.makedirs(XF, exist_ok=True)
REF = os.path.join(OUT, "patient_reference.nii.gz")
MNI = os.path.join(OUT, "mni_brain.nii.gz")

fixed = ants.image_read(REF)
moving = ants.image_read(MNI)
print("Registering with finer settings...")

reg = ants.registration(
    fixed=fixed, moving=moving, type_of_transform="SyN",
    aff_iterations=(2100, 1200, 1200, 100),
    reg_iterations=(100, 70, 50, 20),
    verbose=False)

saved = []
for i, t in enumerate(reg["fwdtransforms"]):
    dst = os.path.join(XF, "fwd_%d_%s" % (i, os.path.basename(t)))
    shutil.copy(t, dst)
    saved.append(dst)
print("Transforms saved (keep order):")
for s in saved:
    print("  ", s)

warped_p = os.path.join(OUT, "mni_warped_fine.nii.gz")
ants.image_write(reg["warpedmovout"], warped_p)

# ---- quantitative check ----
ref = np.asanyarray(nib.load(REF).dataobj).astype(float)
wrp = np.asanyarray(nib.load(warped_p).dataobj).astype(float)
a, b = ref > 0, wrp > 0
dice = 2.0 * (a & b).sum() / (a.sum() + b.sum())
both = a & b
corr = np.corrcoef(ref[both], wrp[both])[0, 1]
print("\nBrain-mask Dice : %.4f" % dice)
print("Intensity corr  : %.4f" % corr)

# ---- edge-overlay QC (the real test) ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def edge(sl):
    g = np.hypot(ndimage.sobel(sl, 0), ndimage.sobel(sl, 1))
    nz = g[g > 0]
    return g > np.percentile(nz, 92) if nz.size else g > 0

views = [("axial", lambda v: np.rot90(v[:, :, v.shape[2] // 2])),
         ("coronal", lambda v: np.rot90(v[:, v.shape[1] // 2, :])),
         ("sagittal", lambda v: np.rot90(v[v.shape[0] // 2, :, :]))]

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for k, (nm, f) in enumerate(views):
    r, w = f(ref), f(wrp)
    ax[k].imshow(r, cmap="gray")
    e = edge(w).astype(float)
    ax[k].imshow(np.ma.masked_where(e == 0, e), cmap="autumn", alpha=0.9)
    ax[k].set_title(nm + " (red = MNI edges on patient ref)")
    ax[k].axis("off")
plt.tight_layout()
png = os.path.join(OUT, "registration_qc_fine.png")
plt.savefig(png, dpi=120)
print("QC figure:", png)