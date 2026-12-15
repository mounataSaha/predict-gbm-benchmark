import os
os.environ["TEMPLATEFLOW_HOME"] = r"D:\templateflow"
import templateflow.api as tf
import nibabel as nib

p = tf.get("MNI152NLin2009cAsym", resolution=1, suffix="T1w", desc=None, extension=".nii.gz")
print("Saved at:", p)

t = nib.load(str(p))
print("MNI shape:", t.shape, "voxel:", t.header.get_zooms())
print(t.affine)