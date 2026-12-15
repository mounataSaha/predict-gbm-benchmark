
import os
import csv
import numpy as np
import nibabel as nib

PROJ = r"D:\brain_tumor_project"
DATA = os.path.join(PROJ, "predict_gbm")
OLD_CSV = os.path.join(PROJ, "results", "coverage_v2.csv")
OUT_DIR = os.path.join(
    PROJ, "results", "qc_local",
    "zero_case_recompute_20261026"
)
os.makedirs(OUT_DIR, exist_ok=True)

SUBJECTS = [
    "Patient-012", "Patient-018", "Patient-021",
    "Patient-032", "Patient-060", "RHUH-0007",
    "RHUH-0026", "tum_gbm_048", "tum_gbm_087",
    "tum_gbm_115", "tum_gbm_133", "tum_gbm_137"
]

PLANS = [
    "standard_plan", "unet_plan", "sbtc_plan",
    "lmi_plan", "gliodil_plan", "pinngbm_plan",
    "gliomap_plan"
]

with open(OLD_CSV, newline="", encoding="utf-8-sig") as f:
    old_rows = {
        (r["subject"], r["plan"]): r
        for r in csv.DictReader(f)
    }

rows = []
errors = []

for subject in SUBJECTS:
    folder = os.path.join(DATA, subject)
    rec_path = os.path.join(folder, "recurrence_preop.nii.gz")
    brain_path = os.path.join(folder, "t1c_bet_mask.nii.gz")

    if not os.path.isfile(rec_path) or not os.path.isfile(brain_path):
        errors.append((subject, "Missing recurrence or brain mask"))
        continue

    rec_img = nib.load(rec_path)
    brain_img = nib.load(brain_path)
    rec = np.asanyarray(rec_img.dataobj)
    brain = np.asanyarray(brain_img.dataobj) > 0

    if rec.shape != brain.shape:
        errors.append((subject, "Recurrence/mask shape mismatch"))
        continue

    target = (rec == 3) & brain
    n_target = int(target.sum())

    for plan_name in PLANS:
        path = os.path.join(folder, plan_name + ".nii.gz")
        old = old_rows.get((subject, plan_name), {})

        if not os.path.isfile(path):
            rows.append({
                "subject": subject, "plan": plan_name,
                "status": "MISSING",
                "target_voxels": n_target
            })
            continue

        img = nib.load(path)
        arr = np.asanyarray(img.dataobj)

        if arr.shape != rec.shape:
            errors.append((subject, plan_name + ": shape mismatch"))
            rows.append({
                "subject": subject, "plan": plan_name,
                "status": "SHAPE_MISMATCH"
            })
            continue

        plan = (arr > 0) & brain
        n_plan = int(plan.sum())
        overlap = int((target & plan).sum())
        coverage = overlap / n_target if n_target else float("nan")

        old_cov = (
            float(old["cov_enh"])
            if old.get("cov_enh", "") != "" else float("nan")
        )
        old_n = (
            int(float(old["n_enh"]))
            if old.get("n_enh", "") != "" else -1
        )
        old_plan_vox = (
            int(float(old["plan_vox"]))
            if old.get("plan_vox", "") != "" else -1
        )

        affine_diff = float(
            np.max(np.abs(img.affine - rec_img.affine))
        )

        rows.append({
            "subject": subject,
            "plan": plan_name,
            "status": "OK",
            "target_voxels": n_target,
            "old_target_voxels": old_n,
            "target_count_matches": n_target == old_n,
            "plan_voxels_brain_masked": n_plan,
            "old_plan_voxels": old_plan_vox,
            "plan_volume_matches": n_plan == old_plan_vox,
            "overlap_voxels": overlap,
            "coverage": coverage,
            "old_coverage": old_cov,
            "coverage_matches": (
                abs(coverage - old_cov) <= 1e-6
                if np.isfinite(old_cov) else False
            ),
            "affine_max_abs_diff": affine_diff
        })

out_csv = os.path.join(OUT_DIR, "zero_case_recompute.csv")
with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
    fields = list(dict.fromkeys(
        key for row in rows for key in row.keys()
    ))
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\n=== INDEPENDENT RECOMPUTATION ===")
print("Subjects requested:", len(SUBJECTS))
print("Rows computed:", sum(r.get("status") == "OK" for r in rows))
print("Errors:", len(errors))

print("\n=== PER-SUBJECT RESULTS ===")
for subject in SUBJECTS:
    rr = [
        r for r in rows
        if r.get("subject") == subject and r.get("status") == "OK"
    ]
    standard = next(
        (r for r in rr if r["plan"] == "standard_plan"), None
    )
    if standard is None:
        print(subject, "| standard plan unavailable")
        continue

    alternatives = [
        r for r in rr if r["plan"] != "standard_plan"
    ]
    positive = [
        r for r in alternatives if r["coverage"] > 0
    ]
    best = max(
        alternatives, key=lambda r: r["coverage"], default=None
    )
    best_text = (
        f"{best['plan']}={100*best['coverage']:.2f}%"
        if best else "unavailable"
    )
    print(
        f"{subject}: target={standard['target_voxels']}, "
        f"standard={100*standard['coverage']:.2f}%, "
        f"positive alternatives={len(positive)}, "
        f"best={best_text}"
    )

ok = [r for r in rows if r.get("status") == "OK"]
print("\n=== COMPARISON WITH OLD CSV ===")
for field in [
    "target_count_matches",
    "plan_volume_matches",
    "coverage_matches"
]:
    bad = [r for r in ok if r.get(field) is not True]
    print(f"{field}: mismatches={len(bad)}")

if errors:
    print("\n=== ERRORS ===")
    for error in errors:
        print(error)

print("\nSaved:", out_csv)
print("Original NIfTI files were not modified.")
