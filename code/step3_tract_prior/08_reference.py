import os, glob
import numpy as np
import nibabel as nib

DATA = r"D:\brain_tumor_project\predict_gbm"
OUT = r"D:\brain_tumor_project\results"
os.makedirs(OUT, exist_ok=True)
N = 40

def load(p):
    return np.asanyarray(nib.load(p).dataobj).astype(np.float32)

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))
rng = np.random.default_rng(0)
pick = [subs[i] for i in rng.choice(len(subs), N, replace=False)]

acc = None
cnt = None
for i, s in enumerate(pick, 1):
    t1c = load(os.path.join(s, "t1c_bet_normalized.nii.gz"))
    tum = load(os.path.join(s, "tumor_seg.nii.gz"))
    ok = (tum == 0) & (t1c > 0)
    if acc is None:
        acc = np.zeros(t1c.shape, np.float32)
        cnt = np.zeros(t1c.shape, np.float32)
    acc += np.where(ok, t1c, 0)
    cnt += ok
    if i % 10 == 0:
        print("...", i, "/", N)

ref = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0).astype(np.float32)
print("Reference shape:", ref.shape)
print("Voxels covered by >=20 subjects:", int((cnt >= 20).sum()))

aff = np.eye(4)
aff[0, 3] = -(ref.shape[0] - 1) / 2.0
aff[1, 3] = -(ref.shape[1] - 1) / 2.0
aff[2, 3] = -(ref.shape[2] - 1) / 2.0

out = os.path.join(OUT, "patient_reference.nii.gz")
nib.save(nib.Nifti1Image(ref, aff), out)
print("Saved:", out)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(np.rot90(ref[:, :, 77]), cmap="gray"); ax[0].set_title("axial")
ax[1].imshow(np.rot90(ref[:, 120, :]), cmap="gray"); ax[1].set_title("coronal")
ax[2].imshow(np.rot90(ref[120, :, :]), cmap="gray"); ax[2].set_title("sagittal")
for a in ax:
    a.axis("off")
plt.tight_layout()
png = os.path.join(OUT, "patient_reference.png")
plt.savefig(png, dpi=110)
print("Saved:", png)