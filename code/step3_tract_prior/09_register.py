import os, shutil
os.environ["TEMPLATEFLOW_HOME"] = r"D:\templateflow"
import numpy as np
import nibabel as nib
import ants
import templateflow.api as tf

OUT = r"D:\brain_tumor_project\results"
XF = r"D:\brain_tumor_project\transforms"
os.makedirs(XF, exist_ok=True)
REF = os.path.join(OUT, "patient_reference.nii.gz")

# --- 1. make skull-stripped MNI brain (patient data is skull-stripped too) ---
t1w_p = str(tf.get("MNI152NLin2009cAsym", resolution=1, suffix="T1w", desc=None, extension=".nii.gz"))
msk_p = str(tf.get("MNI152NLin2009cAsym", resolution=1, suffix="mask", desc="brain", extension=".nii.gz"))
t1 = nib.load(t1w_p)
mask = np.asanyarray(nib.load(msk_p).dataobj) > 0
brain = np.asanyarray(t1.dataobj).astype(np.float32) * mask
mni_brain_p = os.path.join(OUT, "mni_brain.nii.gz")
nib.save(nib.Nifti1Image(brain, t1.affine), mni_brain_p)
print("MNI brain:", brain.shape, "| nonzero voxels:", int(mask.sum()))

# --- 2. register MNI -> patient reference ---
fixed = ants.image_read(REF)
moving = ants.image_read(mni_brain_p)
print("Fixed :", fixed.shape, fixed.spacing)
print("Moving:", moving.shape, moving.spacing)
print("\nRegistering with SyN -- this can take 30-60 minutes. Please wait.\n")

reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="SyN", verbose=True)

# --- 3. save transforms permanently ---
saved = []
for i, t in enumerate(reg["fwdtransforms"]):
    dst = os.path.join(XF, "fwd_%d_%s" % (i, os.path.basename(t)))
    shutil.copy(t, dst)
    saved.append(dst)
print("\nSaved forward transforms (keep this order):")
for s in saved:
    print("  ", s)

warped_p = os.path.join(OUT, "mni_warped_to_patient.nii.gz")
ants.image_write(reg["warpedmovout"], warped_p)
print("Warped MNI saved:", warped_p)

# --- 4. QC figure ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ref = np.asanyarray(nib.load(REF).dataobj)
wrp = np.asanyarray(nib.load(warped_p).dataobj)
z = ref.shape[2] // 2

def n(a):
    a = a.astype(float)
    return a / (a.max() + 1e-6)

fig, ax = plt.subplots(1, 3, figsize=(13, 4.5))
ax[0].imshow(np.rot90(n(ref)[:, :, z]), cmap="gray"); ax[0].set_title("patient reference")
ax[1].imshow(np.rot90(n(wrp)[:, :, z]), cmap="gray"); ax[1].set_title("MNI warped")
rgb = np.stack([np.rot90(n(ref)[:, :, z]), np.rot90(n(wrp)[:, :, z]), np.zeros_like(np.rot90(ref[:, :, z]), float)], -1)
ax[2].imshow(np.clip(rgb, 0, 1)); ax[2].set_title("overlay (red=ref, green=MNI)")
for a in ax:
    a.axis("off")
plt.tight_layout()
png = os.path.join(OUT, "registration_qc.png")
plt.savefig(png, dpi=110)
print("QC figure:", png)