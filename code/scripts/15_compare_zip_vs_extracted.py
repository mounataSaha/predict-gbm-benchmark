
from pathlib import Path
import tempfile
import zipfile

import nibabel as nib
import numpy as np

ROOT = Path(r"D:\brain_tumor_project")
ZIP_PATH = ROOT / "predict_gbm.zip"
SUBJECT = "Patient-001"

FILES = [
    "recurrence_preop.nii.gz",
    "standard_plan.nii.gz",
    "lmi_plan.nii.gz",
    "gliodil_plan.nii.gz",
    "pinngbm_plan.nii.gz",
]

if not ZIP_PATH.exists():
    raise FileNotFoundError(f"ZIP not found: {ZIP_PATH}")

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    members = set(zf.namelist())

    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)

        for filename in FILES:
            member = f"predict_gbm/{SUBJECT}/{filename}"
            extracted = ROOT / "predict_gbm" / SUBJECT / filename

            print(f"\n=== {filename} ===")

            if member not in members:
                print("MISSING FROM ZIP")
                continue

            if not extracted.exists():
                print("MISSING FROM EXTRACTED FOLDER")
                continue

            archive_copy = temp / filename
            archive_copy.write_bytes(zf.read(member))

            original = nib.load(str(archive_copy))
            current = nib.load(str(extracted))

            print("Shape matches:", original.shape == current.shape)
            print(
                "Archive qform/sform:",
                int(original.header["qform_code"]),
                int(original.header["sform_code"]),
            )
            print(
                "Extracted qform/sform:",
                int(current.header["qform_code"]),
                int(current.header["sform_code"]),
            )

            print("Archive affine:")
            print(original.affine)

            print("Extracted affine:")
            print(current.affine)

            print(
                "Affine matches:",
                np.allclose(original.affine, current.affine, atol=1e-6),
            )

            a = np.asanyarray(original.dataobj)
            b = np.asanyarray(current.dataobj)

            same_shape = a.shape == b.shape
            print("Voxel arrays match:", same_shape and np.array_equal(a, b))

            if same_shape:
                print(
                    "Maximum voxel difference:",
                    float(np.max(np.abs(
                        a.astype(np.float64) - b.astype(np.float64)
                    ))),
                )

print("\nComparison complete. No original files were modified.")
