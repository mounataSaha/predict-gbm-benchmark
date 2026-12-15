import os, glob
import numpy as np
import nibabel as nib

DATA = r"D:\brain_tumor_project\predict_gbm"
ATLAS = r"C:\Users\LENOVO\Downloads\Brain Tumor Data"

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))

sri = np.squeeze(nib.load(os.path.join(ATLAS, "sri24_tissue_nifti", "sri24", "pbmap_WM.nii")).get_fdata())
print("SRI24 WM:", sri.shape)

same, flip = [], []
for s in subs[:10]:
    wm = nib.load(os.path.join(s, "wm_pbmap.nii.gz")).get_fdata()
    a = np.corrcoef(wm.ravel(), sri.ravel())[0, 1]
    b = np.corrcoef(wm.ravel(), sri[::-1].ravel())[0, 1]
    same.append(a); flip.append(b)
    print(os.path.basename(s), "as-is: %.3f   x-flipped: %.3f" % (a, b))

print("\nMEAN  as-is: %.3f   x-flipped: %.3f" % (np.mean(same), np.mean(flip)))
print("VERDICT:", "ALIGNED (use as-is)" if np.mean(same) > np.mean(flip) else "FLIPPED (need x-flip)")