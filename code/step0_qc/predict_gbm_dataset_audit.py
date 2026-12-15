# -*- coding: utf-8 -*-
"""
Read-only audit for the PREDICT-GBM dataset.

Default input:
    D:\brain_tumor_project\predict_gbm

Outputs (created in D:\brain_tumor_project\results\dataset_audit):
    subject_audit.csv   one row per subject folder
    file_inventory.csv  one row per file found
    issues.csv          missing files, unreadable images, geometry/label warnings
    audit_summary.txt   human-readable summary

This script does NOT modify or delete dataset files.
Requires: Python, numpy, nibabel
Install missing packages with:
    py -m pip install numpy nibabel
"""

import os
import csv
import sys
import traceback
from pathlib import Path
from collections import Counter

try:
    import numpy as np
    import nibabel as nib
except ImportError as exc:
    print("Missing package:", exc)
    print("Install requirements with: py -m pip install numpy nibabel")
    raise SystemExit(1)


# ---------- EDIT THESE PATHS ONLY IF YOUR FOLDERS ARE DIFFERENT ----------
DATA_DIR = Path(r"D:\brain_tumor_project\predict_gbm")
PROJECT_DIR = Path(r"D:\brain_tumor_project")
OUTPUT_DIR = PROJECT_DIR / "results" / "dataset_audit"
# ------------------------------------------------------------------------

EXPECTED_FILES = [
    "t1c_bet_normalized.nii.gz",
    "flair_bet_normalized.nii.gz",
    "t1c_bet_mask.nii.gz",
    "t1c_warped_longitudinal.nii.gz",
    "tumor_seg.nii.gz",
    "recurrence_preop.nii.gz",
    "wm_pbmap.nii.gz",
    "gm_pbmap.nii.gz",
    "csf_pbmap.nii.gz",
    "standard_plan.nii.gz",
    "unet_pred.nii.gz",
    "unet_plan.nii.gz",
    "sbtc_pred.nii.gz",
    "sbtc_plan.nii.gz",
    "lmi_pred.nii.gz",
    "lmi_plan.nii.gz",
    "gliodil_pred.nii.gz",
    "gliodil_plan.nii.gz",
    "gliomap_pred.nii.gz",
    "gliomap_plan.nii.gz",
    "pinngbm_pred.nii.gz",
    "pinngbm_plan.nii.gz",
]

PLAN_FILES = [
    "standard_plan.nii.gz",
    "unet_plan.nii.gz",
    "sbtc_plan.nii.gz",
    "lmi_plan.nii.gz",
    "gliodil_plan.nii.gz",
    "gliomap_plan.nii.gz",
    "pinngbm_plan.nii.gz",
]

IMAGE_FILES_TO_SUMMARIZE = [
    "t1c_bet_normalized.nii.gz",
    "flair_bet_normalized.nii.gz",
    "tumor_seg.nii.gz",
    "recurrence_preop.nii.gz",
    "wm_pbmap.nii.gz",
    "gm_pbmap.nii.gz",
    "csf_pbmap.nii.gz",
]

def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def safe_load_nifti(path):
    """Load header and image proxy; materialize voxel data only when needed."""
    img = nib.load(str(path))
    return img

def format_values(values, max_items=30):
    vals = [str(x) for x in values]
    if len(vals) > max_items:
        return "|".join(vals[:max_items]) + "|..."
    return "|".join(vals)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_DIR.exists():
        print("ERROR: Dataset folder not found:")
        print(" ", DATA_DIR)
        print("\nEdit DATA_DIR near the top of this script to match your folder.")
        raise SystemExit(2)

    subject_dirs = sorted(p for p in DATA_DIR.iterdir() if p.is_dir())
    if not subject_dirs:
        print("ERROR: No subject subfolders found in:", DATA_DIR)
        print("Make sure DATA_DIR points to the extracted predict_gbm folder, not the ZIP.")
        raise SystemExit(2)

    subject_rows = []
    inventory_rows = []
    issue_rows = []
    shape_counts = Counter()
    unreadable_count = 0
    missing_file_counts = Counter()
    label_totals = Counter()
    processed_subjects = 0

    print("=" * 72)
    print("PREDICT-GBM READ-ONLY DATASET AUDIT")
    print("=" * 72)
    print("Input :", DATA_DIR)
    print("Output:", OUTPUT_DIR)
    print("Subject folders found:", len(subject_dirs))
    print("This script does not modify dataset files.")
    print()

    for idx, subject_dir in enumerate(subject_dirs, 1):
        subject = subject_dir.name
        if idx == 1 or idx % 10 == 0 or idx == len(subject_dirs):
            print(f"[{idx}/{len(subject_dirs)}] {subject}")

        present_names = set()
        for p in sorted(subject_dir.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(DATA_DIR))
                try:
                    size = p.stat().st_size
                except OSError:
                    size = ""
                inventory_rows.append({
                    "subject": subject,
                    "relative_path": rel,
                    "filename": p.name,
                    "size_bytes": size,
                    "extension": "".join(p.suffixes),
                })
                # expected files are normally directly in each subject folder
                if p.parent == subject_dir:
                    present_names.add(p.name)

        missing = [name for name in EXPECTED_FILES if name not in present_names]
        for name in missing:
            missing_file_counts[name] += 1
            issue_rows.append({
                "subject": subject, "severity": "WARNING",
                "issue_type": "MISSING_EXPECTED_FILE",
                "file": name, "details": "Expected file not found directly inside subject folder."
            })

        row = {
            "subject": subject,
            "cohort_guess": subject.rsplit("-", 1)[0].rsplit("_", 1)[0],
            "direct_file_count": len(present_names),
            "recursive_file_count": sum(1 for p in subject_dir.rglob("*") if p.is_file()),
            "missing_expected_count": len(missing),
            "missing_expected_files": "|".join(missing),
            "t1c_shape": "",
            "t1c_voxel_sizes": "",
            "t1c_affine": "",
            "recurrence_unique_labels": "",
            "recurrence_label_voxels": "",
            "enhancing_label3_voxels": "",
            "label4_voxels": "",
            "standard_plan_voxels": "",
            "unet_plan_voxels": "",
            "sbtc_plan_voxels": "",
            "lmi_plan_voxels": "",
            "gliodil_plan_voxels": "",
            "gliomap_plan_voxels": "",
            "pinngbm_plan_voxels": "",
            "geometry_mismatch_count": 0,
            "read_errors": "",
        }

        # Read each NIfTI header; compare geometry with T1c when available.
        reference_shape = None
        reference_affine = None
        geometry_mismatches = []
        read_errors = []

        candidate_files = sorted(
            p for p in subject_dir.rglob("*")
            if p.is_file() and (p.name.endswith(".nii") or p.name.endswith(".nii.gz"))
        )
        images = {}
        for p in candidate_files:
            try:
                img = safe_load_nifti(p)
                shape = tuple(int(v) for v in img.shape)
                affine = np.asarray(img.affine, dtype=float)
                zooms = tuple(float(v) for v in img.header.get_zooms()[:len(shape)])
                shape_counts[str(shape)] += 1

                inventory_rows.append({
                    "subject": subject,
                    "relative_path": str(p.relative_to(DATA_DIR)),
                    "filename": p.name,
                    "size_bytes": p.stat().st_size,
                    "extension": "".join(p.suffixes),
                    "nifti_shape": str(shape),
                    "voxel_sizes": str(zooms),
                    "affine": np.array2string(affine, precision=4, separator=","),
                })
                images[p.name] = (img, shape, affine, zooms)

            except Exception as exc:
                unreadable_count += 1
                read_errors.append(f"{p.name}: {type(exc).__name__}: {exc}")
                issue_rows.append({
                    "subject": subject, "severity": "ERROR",
                    "issue_type": "NIFTI_READ_ERROR", "file": p.name,
                    "details": f"{type(exc).__name__}: {exc}"
                })

        t1_name = "t1c_bet_normalized.nii.gz"
        if t1_name in images:
            _, reference_shape, reference_affine, t1_zooms = images[t1_name]
            row["t1c_shape"] = str(reference_shape)
            row["t1c_voxel_sizes"] = str(t1_zooms)
            row["t1c_affine"] = np.array2string(reference_affine, precision=4, separator=",")

        # Compare shape and affine for key images against T1c.
        if reference_shape is not None:
            for name in IMAGE_FILES_TO_SUMMARIZE + PLAN_FILES:
                if name not in images:
                    continue
                _, shape, affine, _ = images[name]
                reasons = []
                if shape[:3] != reference_shape[:3]:
                    reasons.append(f"shape {shape} vs T1c {reference_shape}")
                if not np.allclose(affine, reference_affine, atol=1e-3, rtol=0):
                    reasons.append("affine differs from T1c")
                if reasons:
                    geometry_mismatches.append(name)
                    issue_rows.append({
                        "subject": subject, "severity": "WARNING",
                        "issue_type": "GEOMETRY_MISMATCH", "file": name,
                        "details": "; ".join(reasons)
                    })
        row["geometry_mismatch_count"] = len(geometry_mismatches)

        # Summarize labels/masks. Data is read only one image at a time.
        for name in IMAGE_FILES_TO_SUMMARIZE:
            if name not in images:
                continue
            try:
                arr = np.asanyarray(images[name][0].dataobj)
                if name == "recurrence_preop.nii.gz":
                    vals, counts = np.unique(arr, return_counts=True)
                    pairs = []
                    for val, count in zip(vals, counts):
                        try:
                            key = int(val)
                        except Exception:
                            key = str(val)
                        label_totals[key] += int(count)
                        pairs.append(f"{key}:{int(count)}")
                    row["recurrence_unique_labels"] = "|".join(str(v) for v in vals)
                    row["recurrence_label_voxels"] = "|".join(pairs)
                    row["enhancing_label3_voxels"] = int(np.count_nonzero(arr == 3))
                    row["label4_voxels"] = int(np.count_nonzero(arr == 4))
                    if np.any(arr != np.rint(arr)):
                        issue_rows.append({
                            "subject": subject, "severity": "WARNING",
                            "issue_type": "NONINTEGER_RECURRENCE_LABELS",
                            "file": name, "details": "Recurrence image contains non-integer values."
                        })
                    if not np.any(arr == 3):
                        issue_rows.append({
                            "subject": subject, "severity": "INFO",
                            "issue_type": "NO_LABEL3_VOXELS",
                            "file": name, "details": "No voxels equal to label 3; verify exclusion rule and label definition."
                        })
                elif name == "tumor_seg.nii.gz":
                    vals = np.unique(arr)
                    if len(vals) > 30:
                        vals = vals[:30]
                    # record segmentation labels in a separate issue/info row
                    issue_rows.append({
                        "subject": subject, "severity": "INFO",
                        "issue_type": "TUMOR_SEG_LABELS",
                        "file": name, "details": "Unique values: " + format_values(vals)
                    })
            except Exception as exc:
                issue_rows.append({
                    "subject": subject, "severity": "ERROR",
                    "issue_type": "VOXEL_DATA_READ_ERROR", "file": name,
                    "details": f"{type(exc).__name__}: {exc}"
                })

        for plan_name in PLAN_FILES:
            if plan_name not in images:
                continue
            try:
                arr = np.asanyarray(images[plan_name][0].dataobj)
                voxels = int(np.count_nonzero(arr > 0))
                col = plan_name.replace(".nii.gz", "") + "_voxels"
                row[col] = voxels
                if voxels == 0:
                    issue_rows.append({
                        "subject": subject, "severity": "WARNING",
                        "issue_type": "EMPTY_PLAN", "file": plan_name,
                        "details": "Plan contains zero voxels > 0."
                    })
            except Exception as exc:
                issue_rows.append({
                    "subject": subject, "severity": "ERROR",
                    "issue_type": "PLAN_DATA_READ_ERROR", "file": plan_name,
                    "details": f"{type(exc).__name__}: {exc}"
                })

        # Warn on plan volumes substantially larger than standard plan.
        std = row.get("standard_plan_voxels")
        if isinstance(std, int) and std > 0:
            for plan_name in PLAN_FILES:
                col = plan_name.replace(".nii.gz", "") + "_voxels"
                v = row.get(col)
                if isinstance(v, int) and v > 0 and v / std > 1.10:
                    issue_rows.append({
                        "subject": subject, "severity": "WARNING",
                        "issue_type": "PLAN_VOLUME_GT_110_PERCENT",
                        "file": plan_name,
                        "details": f"Plan volume {v} voxels; standard plan {std}; ratio={v/std:.3f}. Check comparability."
                    })

        row["read_errors"] = " | ".join(read_errors)
        subject_rows.append(row)
        processed_subjects += 1

    write_csv(OUTPUT_DIR / "subject_audit.csv", subject_rows, list(subject_rows[0].keys()))
    write_csv(OUTPUT_DIR / "file_inventory.csv", inventory_rows,
              ["subject", "relative_path", "filename", "size_bytes", "extension",
               "nifti_shape", "voxel_sizes", "affine"])
    write_csv(OUTPUT_DIR / "issues.csv", issue_rows,
              ["subject", "severity", "issue_type", "file", "details"])

    severity_counts = Counter(r["severity"] for r in issue_rows)
    type_counts = Counter(r["issue_type"] for r in issue_rows)
    with (OUTPUT_DIR / "audit_summary.txt").open("w", encoding="utf-8") as f:
        f.write("PREDICT-GBM READ-ONLY DATASET AUDIT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Input folder: {DATA_DIR}\n")
        f.write(f"Subject folders found: {len(subject_dirs)}\n")
        f.write(f"Subject folders processed: {processed_subjects}\n")
        f.write(f"NIfTI read errors: {unreadable_count}\n")
        f.write(f"Total issue rows: {len(issue_rows)}\n")
        f.write(f"Severity counts: {dict(severity_counts)}\n\n")
        f.write("NIfTI shape frequency (counts files, not subjects):\n")
        for shape, count in shape_counts.most_common():
            f.write(f"  {shape}: {count}\n")
        f.write("\nIssue types:\n")
        for kind, count in type_counts.most_common():
            f.write(f"  {kind}: {count}\n")
        f.write("\nMissing expected files (number of subject folders affected):\n")
        for name, count in missing_file_counts.most_common():
            f.write(f"  {name}: {count}\n")
        f.write("\nRecurrence voxel totals by label across readable recurrence images:\n")
        for label, count in sorted(label_totals.items(), key=lambda kv: str(kv[0])):
            f.write(f"  label {label}: {count}\n")
        f.write("\nInterpretation note:\n")
        f.write("- This is an automated screening report, not a clinical validation.\n")
        f.write("- Label meanings (including label 3/4) must be confirmed from dataset documentation.\n")
        f.write("- Geometry warnings require visual/affine-aware review; a warning is not always an error.\n")
        f.write("- Expected-file checks are based on the project's current scripts and may need adjustment.\n")

    print("\n" + "=" * 72)
    print("AUDIT FINISHED")
    print("=" * 72)
    print("Subjects processed:", processed_subjects)
    print("Issue rows:", len(issue_rows))
    print("NIfTI read errors:", unreadable_count)
    print("\nReports saved to:")
    print(" ", OUTPUT_DIR)
    print("\nUpload these three files here:")
    print("  1. audit_summary.txt")
    print("  2. subject_audit.csv")
    print("  3. issues.csv")
    print("\nFor the first review, file_inventory.csv is optional but useful.")

if __name__ == "__main__":
    main()
