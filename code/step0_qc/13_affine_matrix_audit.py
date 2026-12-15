
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import nibabel as nib

ROOT = Path(r"D:\brain_tumor_project\predict_gbm")
OUT = Path(r"D:\brain_tumor_project\results\qc_local\affine_detail")
OUT.mkdir(parents=True, exist_ok=True)

prefix = re.compile(r"^(tum_gbm_|patient-|rhuh-)", re.I)

subjects = sorted(
    p for p in ROOT.iterdir()
    if p.is_dir() and prefix.match(p.name)
)

files = [
    "recurrence_preop.nii.gz",
    "tumor_seg.nii.gz",
    "standard_plan.nii.gz",
    "unet_plan.nii.gz",
    "sbtc_plan.nii.gz",
    "lmi_plan.nii.gz",
    "gliodil_plan.nii.gz",
    "pinngbm_plan.nii.gz",
    "gliomap_plan.nii.gz",
]

rows = []
errors = []

for i, subject in enumerate(subjects, 1):
    print(f"{i}/{len(subjects)}: {subject.name}")

    ref_path = subject / "recurrence_preop.nii.gz"

    if not ref_path.is_file():
        errors.append({
            "subject": subject.name,
            "file": ref_path.name,
            "error": "Reference image missing"
        })
        continue

    try:
        ref_img = nib.load(str(ref_path))
        ref_aff = ref_img.affine
        ref_axes = nib.aff2axcodes(ref_aff)
        ref_shape = ref_img.shape
    except Exception as e:
        errors.append({
            "subject": subject.name,
            "file": ref_path.name,
            "error": repr(e)
        })
        continue

    for filename in files:
        path = subject / filename

        if not path.is_file():
            continue

        try:
            img = nib.load(str(path))
            aff = img.affine

            qform, qcode = img.get_qform(coded=True)
            sform, scode = img.get_sform(coded=True)

            axes = nib.aff2axcodes(aff)
            delta = aff[:3, 3] - ref_aff[:3, 3]

            diff = np.abs(aff - ref_aff)
            max_diff = float(diff.max())

            row = {
                "subject": subject.name,
                "file": filename,
                "shape": str(img.shape),
                "reference_shape": str(ref_shape),
                "shape_match": img.shape == ref_shape,
                "reference_axes": str(ref_axes),
                "file_axes": str(axes),
                "axes_match": axes == ref_axes,
                "voxel_sizes": str(img.header.get_zooms()[:3]),
                "qform_code": int(qcode),
                "sform_code": int(scode),
                "affine_max_abs_diff": max_diff,
                "affine_match_tol_1e-4": max_diff <= 1e-4,
                "linear_max_abs_diff": float(
                    np.abs(aff[:3, :3] - ref_aff[:3, :3]).max()
                ),
                "origin_delta_x": float(delta[0]),
                "origin_delta_y": float(delta[1]),
                "origin_delta_z": float(delta[2]),
                "reference_affine": json.dumps(ref_aff.tolist()),
                "loaded_affine": json.dumps(aff.tolist()),
                "qform_matrix": (
                    json.dumps(qform.tolist())
                    if qform is not None else ""
                ),
                "sform_matrix": (
                    json.dumps(sform.tolist())
                    if sform is not None else ""
                ),
            }

            rows.append(row)

        except Exception as e:
            errors.append({
                "subject": subject.name,
                "file": filename,
                "error": repr(e)
            })

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "affine_matrix_details.csv", index=False
)

if not df.empty:
    summary = (
        df.groupby("file")
        .agg(
            records=("subject", "size"),
            shape_mismatches=("shape_match", lambda x: int((~x).sum())),
            axis_code_mismatches=("axes_match", lambda x: int((~x).sum())),
            affine_mismatches=(
                "affine_match_tol_1e-4",
                lambda x: int((~x).sum())
            ),
            median_max_abs_diff=("affine_max_abs_diff", "median"),
            maximum_abs_diff=("affine_max_abs_diff", "max"),
            median_origin_delta_x=("origin_delta_x", "median"),
            median_origin_delta_y=("origin_delta_y", "median"),
            median_origin_delta_z=("origin_delta_z", "median"),
        )
        .reset_index()
    )

    summary.to_csv(
        OUT / "affine_matrix_summary.csv", index=False
    )

    print("\n=== MATRIX COMPARISON SUMMARY ===")
    print(summary.to_string(index=False))

pd.DataFrame(
    errors, columns=["subject", "file", "error"]
).to_csv(OUT / "affine_audit_errors.csv", index=False)

print("\nRecords:", len(rows))
print("Audit errors:", len(errors))
print("Reports saved to:", OUT)
print("Original NIfTI files were not modified.")
