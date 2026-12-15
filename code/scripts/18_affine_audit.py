
# -*- coding: utf-8 -*-
"""
18_affine_audit.py

Read-only spatial geometry audit.
Original NIfTI files are never modified.
"""

import os
import csv
import itertools
from datetime import datetime

import numpy as np
import nibabel as nib


PROJ = r"D:\brain_tumor_project"
DATA = os.path.join(PROJ, "predict_gbm")

OUT = os.path.join(
    PROJ, "results", "qc_local", "affine_audit_20261028"
)
os.makedirs(OUT, exist_ok=True)

REFERENCE = "recurrence_preop.nii.gz"

CHECK_FILES = [
    "t1c_bet_normalized.nii.gz",
    "t1c_bet_mask.nii.gz",
    "flair_bet_normalized.nii.gz",
    "tumor_seg.nii.gz",
    "recurrence_preop.nii.gz",
    "standard_plan.nii.gz",
    "unet_plan.nii.gz",
    "sbtc_plan.nii.gz",
    "lmi_plan.nii.gz",
    "gliodil_plan.nii.gz",
    "pinngbm_plan.nii.gz",
    "gliomap_plan.nii.gz",
]

TOL = 1e-4

FIELDS = [
    "subject", "reference_file", "file", "file_path",
    "shape", "reference_shape", "same_shape",
    "orientation", "reference_orientation",
    "voxel_sizes", "reference_voxel_sizes",
    "qform_code", "sform_code",
    "qform_sform_max_abs_delta",
    "affine_max_abs_delta_vs_reference",
    "same_affine_as_reference",
    "reference_origin", "file_origin",
    "world_bbox_overlap_mm3", "flags", "error",
]


def vec_text(values):
    return ",".join("%.4f" % float(v) for v in values)


def get_bbox(img):
    """Axis-aligned world-coordinate bounding box."""
    shape = tuple(int(v) for v in img.shape[:3])

    corners = np.array(
        list(itertools.product(
            *[(0, max(0, n - 1)) for n in shape]
        )),
        dtype=float,
    )

    world = nib.affines.apply_affine(img.affine, corners)

    return world.min(axis=0), world.max(axis=0)


def has_flag(row, flag):
    return flag in row["flags"].split(";")


def write_csv(path, fields, records):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    print("=" * 72)
    print("READ-ONLY AFFINE / GRID AUDIT")
    print("=" * 72)

    if not os.path.isdir(DATA):
        raise FileNotFoundError("Dataset folder not found: " + DATA)

    subjects = sorted(
        name for name in os.listdir(DATA)
        if os.path.isdir(os.path.join(DATA, name))
    )

    rows = []
    missing = []
    errors = []
    reference_errors = []

    for index, subject in enumerate(subjects, 1):
        folder = os.path.join(DATA, subject)
        ref_path = os.path.join(folder, REFERENCE)

        if not os.path.isfile(ref_path):
            reference_errors.append({
                "subject": subject,
                "problem": "Reference recurrence file missing",
                "path": ref_path,
            })
            continue

        try:
            ref = nib.load(ref_path)
            ref_aff = np.asarray(ref.affine, dtype=float)
            ref_shape = tuple(ref.shape[:3])
            ref_axes = "".join(nib.aff2axcodes(ref_aff))
            ref_spacing = nib.affines.voxel_sizes(ref_aff)
            ref_lo, ref_hi = get_bbox(ref)
        except Exception as exc:
            reference_errors.append({
                "subject": subject,
                "problem": "Reference load failed",
                "path": ref_path,
            })
            errors.append({
                "subject": subject,
                "file": REFERENCE,
                "error": repr(exc),
            })
            continue

        for filename in CHECK_FILES:
            path = os.path.join(folder, filename)

            if not os.path.isfile(path):
                missing.append({
                    "subject": subject,
                    "file": filename,
                    "path": path,
                })
                continue

            row = {
                "subject": subject,
                "reference_file": REFERENCE,
                "file": filename,
                "file_path": path,
                "shape": "",
                "reference_shape": str(ref_shape),
                "same_shape": "",
                "orientation": "",
                "reference_orientation": ref_axes,
                "voxel_sizes": "",
                "reference_voxel_sizes": vec_text(ref_spacing),
                "qform_code": "",
                "sform_code": "",
                "qform_sform_max_abs_delta": "",
                "affine_max_abs_delta_vs_reference": "",
                "same_affine_as_reference": "",
                "reference_origin": vec_text(ref_aff[:3, 3]),
                "file_origin": "",
                "world_bbox_overlap_mm3": "",
                "flags": "",
                "error": "",
            }

            try:
                img = nib.load(path)
                aff = np.asarray(img.affine, dtype=float)

                shape = tuple(img.shape[:3])
                axes = "".join(nib.aff2axcodes(aff))
                spacing = nib.affines.voxel_sizes(aff)

                qform, qcode = img.get_qform(coded=True)
                sform, scode = img.get_sform(coded=True)

                delta = float(np.max(np.abs(aff - ref_aff)))
                same_shape = shape == ref_shape
                same_affine = np.allclose(
                    aff, ref_aff, atol=TOL, rtol=0
                )

                qs_delta = None
                if qform is not None and sform is not None:
                    qs_delta = float(
                        np.max(np.abs(qform - sform))
                    )

                lo, hi = get_bbox(img)
                overlap_lengths = np.maximum(
                    0, np.minimum(ref_hi, hi) - np.maximum(ref_lo, lo)
                )
                bbox_overlap = float(np.prod(overlap_lengths))

                flags = []

                if not same_shape:
                    flags.append("SHAPE_MISMATCH")

                if not same_affine:
                    flags.append("AFFINE_MISMATCH")

                if axes != ref_axes:
                    flags.append("ORIENTATION_MISMATCH")

                if int(qcode) == 0 and int(scode) == 0:
                    flags.append("NO_VALID_QFORM_SFORM")

                if qs_delta is not None and qs_delta > TOL:
                    flags.append("QFORM_SFORM_MISMATCH")

                if not flags:
                    flags.append("OK")

                row.update({
                    "shape": str(tuple(img.shape)),
                    "same_shape": same_shape,
                    "orientation": axes,
                    "voxel_sizes": vec_text(spacing),
                    "qform_code": int(qcode),
                    "sform_code": int(scode),
                    "qform_sform_max_abs_delta":
                        "" if qs_delta is None else round(qs_delta, 6),
                    "affine_max_abs_delta_vs_reference":
                        round(delta, 6),
                    "same_affine_as_reference": same_affine,
                    "file_origin": vec_text(aff[:3, 3]),
                    "world_bbox_overlap_mm3": round(bbox_overlap, 3),
                    "flags": ";".join(flags),
                })

            except Exception as exc:
                row["flags"] = "LOAD_ERROR"
                row["error"] = repr(exc)
                errors.append({
                    "subject": subject,
                    "file": filename,
                    "error": repr(exc),
                })

            rows.append(row)

        if index % 40 == 0 or index == len(subjects):
            print("Checked subject folders: %d / %d" %
                  (index, len(subjects)))

    # Per-file results
    audit_path = os.path.join(OUT, "per_file_affine_audit.csv")
    write_csv(audit_path, FIELDS, rows)

    missing_path = os.path.join(OUT, "missing_files.csv")
    write_csv(
        missing_path,
        ["subject", "file", "path"],
        missing,
    )

    ref_error_path = os.path.join(OUT, "reference_errors.csv")
    write_csv(
        ref_error_path,
        ["subject", "problem", "path"],
        reference_errors,
    )

    error_path = os.path.join(OUT, "load_errors.csv")
    write_csv(
        error_path,
        ["subject", "file", "error"],
        errors,
    )

    # Per-subject summary
    subject_rows = []

    for subject in subjects:
        sr = [
            r for r in rows
            if r["subject"] == subject and r["flags"] != "LOAD_ERROR"
        ]

        def count_flag(flag):
            return sum(has_flag(r, flag) for r in sr)

        flagged_files = [
            r["file"] for r in sr
            if r["flags"] != "OK"
        ]

        subject_rows.append({
            "subject": subject,
            "files_checked": len(sr),
            "affine_mismatches": count_flag("AFFINE_MISMATCH"),
            "shape_mismatches": count_flag("SHAPE_MISMATCH"),
            "orientation_mismatches":
                count_flag("ORIENTATION_MISMATCH"),
            "qform_sform_mismatches":
                count_flag("QFORM_SFORM_MISMATCH"),
            "missing_valid_forms":
                count_flag("NO_VALID_QFORM_SFORM"),
            "flagged_files": ";".join(flagged_files),
        })

    subject_path = os.path.join(OUT, "subject_summary.csv")
    subject_fields = [
        "subject", "files_checked", "affine_mismatches",
        "shape_mismatches", "orientation_mismatches",
        "qform_sform_mismatches", "missing_valid_forms",
        "flagged_files",
    ]
    write_csv(subject_path, subject_fields, subject_rows)

    # Human-readable summary
    lines = [
        "AFFINE AUDIT SUMMARY",
        "Created: " + datetime.now().isoformat(timespec="seconds"),
        "Reference per subject: " + REFERENCE,
        "Subject folders: %d" % len(subjects),
        "Files checked: %d" % len(rows),
        "Missing files: %d" % len(missing),
        "Load errors: %d" % len(errors),
        "Reference errors: %d" % len(reference_errors),
        "",
        "RESULTS BY FILE",
    ]

    for filename in CHECK_FILES:
        rr = [r for r in rows if r["file"] == filename]

        lines.append(
            "%-30s checked=%3d affine_mismatch=%3d "
            "shape_mismatch=%3d qform_sform_mismatch=%3d "
            "no_valid_forms=%3d" % (
                filename,
                len(rr),
                sum(has_flag(r, "AFFINE_MISMATCH") for r in rr),
                sum(has_flag(r, "SHAPE_MISMATCH") for r in rr),
                sum(has_flag(r, "QFORM_SFORM_MISMATCH") for r in rr),
                sum(has_flag(r, "NO_VALID_QFORM_SFORM") for r in rr),
            )
        )

    summary_path = os.path.join(OUT, "summary.txt")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "=" * 72)
    print("\n".join(lines))
    print("\nSaved reports:")
    print(audit_path)
    print(subject_path)
    print(missing_path)
    print(ref_error_path)
    print(error_path)
    print(summary_path)

    print("\nOriginal NIfTI files were NOT modified.")
    print("This audit does NOT repair or resample any image.")


if __name__ == "__main__":
    main()
