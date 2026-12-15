# -*- coding: utf-8 -*-
"""
Read-only project inventory for D:\brain_tumor_project.

This does NOT open or modify medical image voxel data and does NOT list every
file inside predict_gbm (the raw dataset). It records:
- project files outside the raw predict_gbm folder
- recursive folder counts and sizes
- subject-folder count and file counts inside predict_gbm
- key code/notebook/log/result file inventory

Output folder:
    D:\brain_tumor_project\results\project_inventory
"""

import csv
from pathlib import Path
from datetime import datetime

ROOT = Path(r"D:\brain_tumor_project")
DATA = ROOT / "predict_gbm"
OUT = ROOT / "results" / "project_inventory"

def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def main():
    if not ROOT.is_dir():
        print("ERROR: Project folder not found:", ROOT)
        raise SystemExit(1)

    OUT.mkdir(parents=True, exist_ok=True)
    inventory = []
    folder_rows = []
    subject_rows = []

    # File inventory excludes the huge raw patient folder, but includes
    # atlas, transforms, tracts, results, scripts, logs, archives and docs.
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(ROOT)
            if rel.parts and rel.parts[0].lower() == "predict_gbm":
                continue
            st = p.stat()
            inventory.append({
                "relative_path": str(rel),
                "size_bytes": st.st_size,
                "modified_time": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                "suffixes": "".join(p.suffixes),
            })
        except (OSError, ValueError):
            pass

    # Folder summary includes all folders but counts only metadata, not contents.
    for d in [ROOT] + sorted(p for p in ROOT.rglob("*") if p.is_dir()):
        try:
            rel = "." if d == ROOT else str(d.relative_to(ROOT))
            if rel.startswith("predict_gbm" + "\\"):
                # summarize the raw data folder at cohort/subject level only below
                continue
            files = [p for p in d.iterdir() if p.is_file()]
            children = [p for p in d.iterdir() if p.is_dir()]
            total_bytes = sum(p.stat().st_size for p in files if p.exists())
            folder_rows.append({
                "relative_folder": rel,
                "direct_file_count": len(files),
                "direct_subfolder_count": len(children),
                "direct_file_bytes": total_bytes,
            })
        except OSError:
            pass

    # Subject-level folder counts, without reading NIfTI content.
    if DATA.is_dir():
        for s in sorted(p for p in DATA.iterdir() if p.is_dir()):
            try:
                files = [p for p in s.rglob("*") if p.is_file()]
                nifti = [p for p in files if p.name.endswith(".nii") or p.name.endswith(".nii.gz")]
                subject_rows.append({
                    "subject": s.name,
                    "recursive_file_count": len(files),
                    "nifti_count": len(nifti),
                    "total_bytes": sum(p.stat().st_size for p in files),
                })
            except OSError:
                pass

    write_csv(OUT / "project_file_inventory.csv", inventory,
              ["relative_path", "size_bytes", "modified_time", "suffixes"])
    write_csv(OUT / "folder_summary.csv", folder_rows,
              ["relative_folder", "direct_file_count", "direct_subfolder_count", "direct_file_bytes"])
    write_csv(OUT / "subject_folder_summary.csv", subject_rows,
              ["subject", "recursive_file_count", "nifti_count", "total_bytes"])

    print("=" * 68)
    print("PROJECT INVENTORY FINISHED (read-only)")
    print("=" * 68)
    print("Project root:", ROOT)
    print("Subject folders counted:", len(subject_rows))
    print("Non-raw-dataset files inventoried:", len(inventory))
    print("Folders summarized:", len(folder_rows))
    print("\nReports saved to:", OUT)
    print("Upload these three CSVs:")
    print("  1. project_file_inventory.csv")
    print("  2. folder_summary.csv")
    print("  3. subject_folder_summary.csv")
    print("\nNo raw NIfTI voxel data was read or changed.")

if __name__ == "__main__":
    main()
