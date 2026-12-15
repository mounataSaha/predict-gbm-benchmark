import os, glob, time
import numpy as np
import nibabel as nib
import ants

ATLAS = r"C:\Users\LENOVO\Downloads\Brain Tumor Data\hcp1065_prob_coverage_nifti\prob"
OUT = r"D:\brain_tumor_project\results"
XF = r"D:\brain_tumor_project\transforms_fine"
DST = r"D:\brain_tumor_project\tracts_patient"
os.makedirs(DST, exist_ok=True)

REF = os.path.join(OUT, "patient_reference.nii.gz")
fixed = ants.image_read(REF)

# transform order matters: Warp first, then GenericAffine
tx = sorted(glob.glob(os.path.join(XF, "fwd_*")))
tx = [t for t in tx if "Warp" in t] + [t for t in tx if "GenericAffine" in t]
print("Using transforms:")
for t in tx:
    print("  ", os.path.basename(t))

tracts = sorted(glob.glob(os.path.join(ATLAS, "*.nii.gz")))
print("\nTracts found:", len(tracts))

t0 = time.time()
summary = np.zeros(fixed.shape, np.float32)
for i, p in enumerate(tracts, 1):
    name = os.path.basename(p).replace(".nii.gz", "")
    mov = ants.image_read(p)
    w = ants.apply_transforms(fixed=fixed, moving=mov, transformlist=tx,
                              interpolator="linear")
    arr = w.numpy().astype(np.float32)
    if i == 1:
        src = ants.image_read(p).numpy()
        print("Source value range: %.3f to %.3f" % (src.min(), src.max()))
        print("Warped value range: %.3f to %.3f" % (arr.min(), arr.max()))
    ants.image_write(w, os.path.join(DST, name + ".nii.gz"))
    summary = np.maximum(summary, arr)
    if i % 10 == 0:
        print("...", i, "/", len(tracts), "(%.0f s)" % (time.time() - t0))

ref_img = nib.load(REF)
nib.save(nib.Nifti1Image(summary, ref_img.affine),
         os.path.join(OUT, "tract_max_patient.nii.gz"))
print("\nDone in %.0f s" % (time.time() - t0))
print("Saved 64 warped tracts to:", DST)
print("Saved combined max map:", os.path.join(OUT, "tract_max_patient.nii.gz"))

# ---- QC figure: 4 named tracts on the reference ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ref = np.asanyarray(ref_img.dataobj).astype(float)
show = ["Corticospinal_Tract_L", "Corticospinal_Tract_R",
        "Arcuate_Fasciculus_L", "Corpus_Callosum_Body"]
fig, ax = plt.subplots(1, 4, figsize=(18, 5))
for k, nm in enumerate(show):
    f = os.path.join(DST, nm + ".nii.gz")
    ax[k].axis("off")
    if not os.path.exists(f):
        ax[k].set_title(nm + " (missing)")
        continue
    t = np.asanyarray(nib.load(f).dataobj).astype(float)
    z = int(np.argmax(t.sum(axis=(0, 1))))
    ax[k].imshow(np.rot90(ref[:, :, z]), cmap="gray")
    m = np.rot90(t[:, :, z])
    ax[k].imshow(np.ma.masked_where(m <= 0.05, m), cmap="autumn", alpha=0.75)
    ax[k].set_title(nm + "\nz=%d" % z, fontsize=9)
plt.tight_layout()
png = os.path.join(OUT, "tracts_qc.png")
plt.savefig(png, dpi=110)
print("QC figure:", png)