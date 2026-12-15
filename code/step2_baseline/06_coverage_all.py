import os, glob, csv
import numpy as np
import nibabel as nib

DATA = r"D:\brain_tumor_project\predict_gbm"
OUT = r"D:\brain_tumor_project\results"
os.makedirs(OUT, exist_ok=True)
PLANS = ["standard_plan", "unet_plan", "sbtc_plan", "lmi_plan",
         "gliodil_plan", "pinngbm_plan", "gliomap_plan"]

def load(p):
    return np.asanyarray(nib.load(p).dataobj)

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))
rows = []

for i, s in enumerate(subs, 1):
    name = os.path.basename(s)
    cohort = name.rsplit("-", 1)[0].rsplit("_", 1)[0]
    rec = load(os.path.join(s, "recurrence_preop.nii.gz"))
    enh = (rec == 3)
    allrec = np.isin(rec, [1, 2, 3])
    if enh.sum() == 0:
        continue
    for p in PLANS:
        f = os.path.join(s, p + ".nii.gz")
        if not os.path.exists(f):
            continue
        plan = load(f) > 0
        rows.append({
            "subject": name, "cohort": cohort, "plan": p,
            "cov_enh": float((enh & plan).sum()) / float(enh.sum()),
            "cov_all": float((allrec & plan).sum()) / float(allrec.sum()),
            "plan_vox": int(plan.sum()),
        })
    if i % 20 == 0:
        print("...", i, "/", len(subs))

csv_path = os.path.join(OUT, "coverage_all.csv")
with open(csv_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nSaved:", csv_path, "| rows:", len(rows))

print("\n=== OVERALL ===")
print("%-16s %6s %10s %10s %12s" % ("PLAN", "n", "ENH COV", "ALL COV", "MEAN VOX"))
for p in PLANS:
    r = [x for x in rows if x["plan"] == p]
    if r:
        print("%-16s %6d %9.1f%% %9.1f%% %12.0f" % (
            p, len(r), 100*np.mean([x["cov_enh"] for x in r]),
            100*np.mean([x["cov_all"] for x in r]),
            np.mean([x["plan_vox"] for x in r])))

print("\n=== BY COHORT (enhancing coverage) ===")
for c in sorted({x["cohort"] for x in rows}):
    print("\n--", c)
    for p in PLANS:
        r = [x for x in rows if x["plan"] == p and x["cohort"] == c]
        if r:
            print("   %-16s n=%-4d %6.1f%%" % (p, len(r), 100*np.mean([x["cov_enh"] for x in r])))