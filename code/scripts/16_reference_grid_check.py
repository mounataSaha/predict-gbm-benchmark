from pathlib import Path
import csv
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

ROOT = Path(r"D:\brain_tumor_project")
SUBJECT = ROOT / "predict_gbm" / "Patient-001"
OUT = ROOT / "results" / "qc_local" / "reference_grid_check"
OUT.mkdir(parents=True, exist_ok=True)

reference_file = SUBJECT / "recurrence_preop.nii.gz"
ref = nib.load(str(reference_file))
ref_data = np.asanyarray(ref.dataobj) > 0

files = [
    "t1c_bet_normalized.nii.gz",
    "t1c_warped_longitudinal.nii.gz",
    "tumor_seg.nii.gz",
    "standard_plan.nii.gz",
    "lmi_plan.nii.gz",
    "gliodil_plan.nii.gz",
    "pinngbm_plan.nii.gz",
    "sbtc_plan.nii.gz",
    "unet_plan.nii.gz",
]

rows = []

print("REFERENCE: recurrence_preop.nii.gz")
print("Shape:", ref.shape)
print("Affine:")
print(ref.affine)

for filename in files:
    path = SUBJECT / filename

    if not path.exists():
        print("\nMISSING:", filename)
        continue

    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)

    affine_match = (
        img.shape == ref.shape
        and np.allclose(img.affine, ref.affine, atol=1e-4)
    )

    index_overlap = ""
    physical_overlap = ""

    if data.ndim == 3:
        mask = data > 0

        if mask.shape == ref_data.shape:
            index_overlap = int(np.count_nonzero(mask & ref_data))

        aligned = resample_from_to(
            img, (ref.shape, ref.affine), order=0
        )
        aligned_mask = np.asanyarray(aligned.dataobj) > 0

        physical_overlap = int(
            np.count_nonzero(aligned_mask & ref_data)
        )

    row = {
        "file": filename,
        "shape": str(img.shape),
        "qform_code": int(img.header["qform_code"]),
        "sform_code": int(img.header["sform_code"]),
        "same_grid_as_reference": affine_match,
        "index_overlap_voxels": index_overlap,
        "physical_overlap_voxels": physical_overlap,
        "affine": repr(img.affine.tolist()),
    }
    rows.append(row)

    print(f"\n=== {filename} ===")
    print("Shape:", img.shape)
    print("qform/sform:",
          row["qform_code"], row["sform_code"])
    print("Same grid as reference:", affine_match)
    print("Index overlap:", index_overlap)
    print("Physical overlap:", physical_overlap)
    print("Affine:")
    print(img.affine)

report = OUT / "reference_grid_check.csv"

with report.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nReport saved:", report)
print("Original NIfTI files were not modified.")