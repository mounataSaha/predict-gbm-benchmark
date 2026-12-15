import os, glob
import nibabel as nib

DATA = r"D:\brain_tumor_project\predict_gbm"
ATLAS = r"C:\Users\LENOVO\Downloads\Brain Tumor Data"

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))
print("Subjects:", len(subs))
print("Files per subject:", len(os.listdir(subs[0])))

a = nib.load(os.path.join(subs[0], "t1c_bet_normalized.nii.gz"))
print("\nPATIENT shape:", a.shape, "voxel:", a.header.get_zooms())
print(a.affine)

b = nib.load(os.path.join(ATLAS, "sri24_anatomy_nifti", "sri24", "spgr.nii"))
print("\nSRI24 shape:", b.shape, "voxel:", b.header.get_zooms())
print(b.affine)

c = nib.load(os.path.join(ATLAS, "hcp1065_prob_coverage_nifti", "prob", "Corticospinal_Tract_L.nii.gz"))
print("\nTRACT shape:", c.shape, "voxel:", c.header.get_zooms())
print(c.affine)