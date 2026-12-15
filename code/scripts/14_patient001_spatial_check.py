
from pathlib import Path
import csv
import json
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to

ROOT = Path(r"D:\brain_tumor_project\predict_gbm\Patient-001")
OUT = Path(
    r"D:\brain_tumor_project\results\qc_local"
    r"\spatial_check_patient001"
)
OUT.mkdir(parents=True, exist_ok=True)

REFERENCE = "recurrence_preop.nii.gz"

PLANS = {
    "standard_plan.nii.gz",
    "lmi_plan.nii.gz",
    "gliodil_plan.nii.gz",
    "gliomap_plan.nii.gz",
    "unet_plan.nii.gz",
    "sbtc_plan.nii.gz",
    "pinngbm_plan.nii.gz",
}

FILES = [
    REFERENCE,
    "t1c_warped_longitudinal.nii.gz",
    "t1c_bet_mask.nii.gz",
    "tumor_seg.nii.gz",
    *sorted(PLANS),
]


def dice(a, b):
    denominator = int(a.sum()) + int(b.sum())
    if denominator == 0:
        return 0.0
    return 2.0 * np.count_nonzero(a & b) / denominator


ref_path = ROOT / REFERENCE
if not ref_path.is_file():
    raise FileNotFoundError(f"Reference missing: {ref_path}")

ref_img = nib.load(str(ref_path))
ref_data = np.asarray(ref_img.dataobj)
ref_mask = ref_data > 0

print("REFERENCE:", ref_path)
print("Reference shape:", ref_img.shape)
print("Reference nonzero voxels:", int(ref_mask.sum()))
print("Reference affine:")
print(ref_img.affine)

rows = []

for name in FILES:
    path = ROOT / name
    row = {
        "file": name,
        "status": "OK",
        "shape": "",
        "dtype": "",
        "axes": "",
        "qform_code": "",
        "sform_code": "",
        "affine": "",
        "nonzero_voxels": "",
        "bbox_min": "",
        "bbox_max": "",
        "same_index_intersection": "",
        "same_index_dice": "",
        "physical_intersection": "",
        "physical_dice": "",
        "physical_recurrence_coverage_pct": "",
        "note": "",
    }

    if not path.is_file():
        row["status"] = "MISSING"
        rows.append(row)
        print("MISSING:", name)
        continue

    try:
        img = nib.load(str(path))
        data = np.asarray(img.dataobj)
        mask = data > 0

        row["shape"] = str(img.shape)
        row["dtype"] = str(data.dtype)
        row["axes"] = str(nib.aff2axcodes(img.affine))
        row["qform_code"] = int(img.header["qform_code"])
        row["sform_code"] = int(img.header["sform_code"])
        row["affine"] = json.dumps(
            np.round(img.affine, 5).tolist()
        )
        row["nonzero_voxels"] = int(mask.sum())

        if mask.any():
            coords = np.where(mask)
            row["bbox_min"] = str(
                [int(c.min()) for c in coords]
            )
            row["bbox_max"] = str(
                [int(c.max()) for c in coords]
            )

        if name in PLANS:
            if img.shape != ref_img.shape:
                row["note"] = "Shape mismatch; comparison skipped"
            else:
                intersection = int(
                    np.count_nonzero(mask & ref_mask)
                )
                row["same_index_intersection"] = intersection
                row["same_index_dice"] = round(
                    dice(mask, ref_mask), 6
                )

            # Resample a copy into the recurrence's physical grid.
            # This does NOT modify the source NIfTI file.
            resampled = resample_from_to(
                img,
                (ref_img.shape, ref_img.affine),
                order=0,
                mode="constant",
                cval=0,
            )
            physical_mask = (
                np.asarray(resampled.dataobj) > 0
            )

            physical_intersection = int(
                np.count_nonzero(physical_mask & ref_mask)
            )
            row["physical_intersection"] = (
                physical_intersection
            )
            row["physical_dice"] = round(
                dice(physical_mask, ref_mask), 6
            )

            if ref_mask.sum():
                row["physical_recurrence_coverage_pct"] = (
                    round(
                        100 * physical_intersection
                        / int(ref_mask.sum()),
                        4,
                    )
                )

            row["note"] += (
                " Diagnostic overlap uses all recurrence "
                "labels, NOT the paper's official cov_enh metric."
            )

        print(
            name,
            "| axes =", row["axes"],
            "| nonzero =", row["nonzero_voxels"],
            "| index intersection =", row["same_index_intersection"],
            "| physical intersection =", row["physical_intersection"],
        )

    except Exception as exc:
        row["status"] = "ERROR"
        row["note"] = repr(exc)
        print("ERROR:", name, repr(exc))

    rows.append(row)

report = OUT / "geometry_overlap_summary.csv"

with report.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

print("\n=== FINAL SUMMARY ===")
print("Files checked:", len(rows))
print("Errors:", sum(r["status"] == "ERROR" for r in rows))
print("Missing:", sum(r["status"] == "MISSING" for r in rows))
print("Report saved to:", report)
print("Original NIfTI files were not modified.")
