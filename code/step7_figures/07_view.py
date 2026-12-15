import os, glob
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = r"D:\brain_tumor_project\predict_gbm"
OUT = r"D:\brain_tumor_project\results"
os.makedirs(OUT, exist_ok=True)

def load(p):
    return np.asanyarray(nib.load(p).dataobj).astype(float)

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))
s = subs[0]
name = os.path.basename(s)

t1c = load(os.path.join(s, "t1c_bet_normalized.nii.gz"))
tum = load(os.path.join(s, "tumor_seg.nii.gz"))
rec = load(os.path.join(s, "recurrence_preop.nii.gz"))
plan = load(os.path.join(s, "standard_plan.nii.gz"))

z = int(np.argmax(tum.sum(axis=(0, 1))))
print("Subject:", name, "| slice z =", z, "| volume shape:", t1c.shape)

def sl(a):
    return np.rot90(a[:, :, z])

def over(axis, base, mask, cmap, title, alpha=0.6):
    axis.imshow(sl(base), cmap="gray")
    m = sl(mask)
    axis.imshow(np.ma.masked_where(m == 0, m), cmap=cmap, alpha=alpha)
    axis.set_title(title)
    axis.axis("off")

fig, ax = plt.subplots(1, 4, figsize=(16, 4.5))
ax[0].imshow(sl(t1c), cmap="gray"); ax[0].set_title("T1c (MRI)"); ax[0].axis("off")
over(ax[1], t1c, tum, "autumn", "tumor_seg")
over(ax[2], t1c, rec, "cool", "recurrence")
over(ax[3], t1c, plan, "spring", "standard_plan", 0.35)

plt.tight_layout()
out = os.path.join(OUT, "view_" + name + ".png")
plt.savefig(out, dpi=110)
print("Saved:", out)