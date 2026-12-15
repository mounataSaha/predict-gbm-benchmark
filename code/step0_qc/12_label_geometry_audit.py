
from pathlib import Path
import re
import numpy as np
import pandas as pd
import nibabel as nib

ROOT = Path(r"D:\brain_tumor_project\predict_gbm")
OUT = Path(r"D:\brain_tumor_project\results\qc_local")
OUT.mkdir(parents=True, exist_ok=True)

assert ROOT.is_dir(), f"Dataset folder not found: {ROOT}"

prefix = re.compile(r"^(tum_gbm_|patient-|rhuh-)", re.I)
subjects = sorted(
    p for p in ROOT.iterdir()
    if p.is_dir() and prefix.match(p.name)
)

plans = [
    "standard_plan.nii.gz",
    "unet_plan.nii.gz",
    "sbtc_plan.nii.gz",
    "lmi_plan.nii.gz",
    "gliodil_plan.nii.gz",
    "pinngbm_plan.nii.gz",
    "gliomap_plan.nii.gz",
]

targets = [
    "recurrence_preop.nii.gz",
    "tumor_seg.nii.gz",
    *plans,
]

inventory = []
labels = []
geometry = []
errors = []

for idx, subject in enumerate(subjects, 1):
    print(f"Checking {idx}/{len(subjects)}: {subject.name}")

    reference = None
    reference_shape = None

    ref_path = subject / "recurrence_preop.nii.gz"
    if ref_path.is_file():
        try:
            ref_img = nib.load(str(ref_path))
            reference = ref_img.affine.copy()
            reference_shape = ref_img.shape
        except Exception as e:
            errors.append({
                "subject": subject.name,
                "file": ref_path.name,
                "error": repr(e)
            })

    for filename in targets:
        path = subject / filename
        exists = path.is_file()

        inventory.append({
            "subject": subject.name,
            "file": filename,
            "exists": exists,
            "size_bytes": path.stat().st_size if exists else None
        })

        if not exists:
            continue

        try:
            img = nib.load(str(path))
            shape = tuple(img.shape)
            affine = img.affine
            zooms = img.header.get_zooms()[:3]

            geometry.append({
                "subject": subject.name,
                "file": filename,
                "shape": str(shape),
                "voxel_sizes": str(tuple(zooms)),
                "qform_code": int(img.header["qform_code"]),
                "sform_code": int(img.header["sform_code"]),
                "same_shape_as_recurrence": (
                    shape == reference_shape
                    if reference_shape is not None else None
                ),
                "same_affine_as_recurrence": (
                    bool(np.allclose(
                        affine, reference, rtol=0, atol=1e-4
                    ))
                    if reference is not None else None
                ),
            })

            if filename in (
                "recurrence_preop.nii.gz",
                "tumor_seg.nii.gz"
            ):
                data = np.asanyarray(img.dataobj)
                values, counts = np.unique(
                    data, return_counts=True
                )

                for value, count in zip(values, counts):
                    labels.append({
                        "subject": subject.name,
                        "file": filename,
                        "label_value": str(value),
                        "voxel_count": int(count),
                        "shape": str(shape),
                    })

        except Exception as e:
            errors.append({
                "subject": subject.name,
                "file": filename,
                "error": repr(e)
            })

pd.DataFrame(inventory).to_csv(
    OUT / "subject_file_inventory.csv", index=False
)
pd.DataFrame(labels).to_csv(
    OUT / "label_value_counts.csv", index=False
)
pd.DataFrame(geometry).to_csv(
    OUT / "geometry_qc.csv", index=False
)
pd.DataFrame(errors, columns=[
    "subject", "file", "error"
]).to_csv(
    OUT / "nifti_read_errors.csv", index=False
)

print("\n=== QC SUMMARY ===")
print("Subject folders:", len(subjects))
print("Inventory rows:", len(inventory))
print("Label-count rows:", len(labels))
print("Geometry rows:", len(geometry))
print("NIfTI read errors:", len(errors))
print("Reports saved to:", OUT)
print("Original NIfTI files were not modified.")
