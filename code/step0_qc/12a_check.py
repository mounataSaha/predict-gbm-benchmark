# -*- coding: utf-8 -*-
"""
12a_check.py  -  JACHAI ONLY.  Kono file bodlabe na, kichu likhbe na.
"""

import os, glob
import numpy as np
import nibabel as nib

DATA  = r"D:\brain_tumor_project\predict_gbm"
OUT   = r"D:\brain_tumor_project\results"
TRACT = r"D:\brain_tumor_project\tracts_patient"
REF   = os.path.join(OUT, "patient_reference.nii.gz")

ATLAS = r"C:\Users\LENOVO\Downloads\Brain Tumor Data\hcp1065_prob_coverage_nifti\prob"
SRI_ROOT = r"C:\Users\LENOVO\Downloads\Brain Tumor Data"

LINE = "=" * 68


def centroid_vox(arr, thr=0.05):
    m = arr > thr
    if m.sum() == 0:
        return None
    w = arr[m]
    idx = np.argwhere(m)
    return (idx * w[:, None]).sum(0) / w.sum()


def vox2world(aff, v):
    return aff[:3, :3].dot(np.asarray(v)) + aff[:3, 3]


def show_aff(name, aff):
    print("  %-26s x-dir=%+.0f  offset=(%.1f, %.1f, %.1f)"
          % (name, aff[0, 0], aff[0, 3], aff[1, 3], aff[2, 3]))


print(LINE)
print("  A.  LEFT / RIGHT  JACHAI")
print(LINE)

print("\n[A1] Affine tulona\n")

subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))
print("Subject folder:", len(subs))

pat_aff = None
if subs:
    cand = glob.glob(os.path.join(subs[0], "*t1c*.nii.gz")) or \
           glob.glob(os.path.join(subs[0], "*.nii.gz"))
    if cand:
        img = nib.load(cand[0])
        pat_aff = img.affine
        show_aff("PATIENT (" + os.path.basename(cand[0])[:18] + ")", pat_aff)
        print("  %-26s shape=%s" % ("", img.shape))

sri_files = []
for pat in ["**/*sri24*.nii.gz", "**/sri24*/*.nii.gz", "**/*SRI24*.nii.gz"]:
    sri_files += glob.glob(os.path.join(SRI_ROOT, pat), recursive=True)
sri_files = sorted(set(sri_files))

sri_aff = None
if not sri_files:
    print("\n  [!] SRI24 file pawa jayni ei folder-e:", SRI_ROOT)
    print("      SRI_ROOT line ta thik kore dao.")
else:
    print("\n  SRI24 file pawa gechhe:", len(sri_files))
    for f in sri_files[:6]:
        a = nib.load(f)
        print("   ", os.path.basename(f), a.shape)
    for f in sri_files:
        a = nib.load(f)
        if a.shape[:3] == (240, 240, 155):
            sri_aff = a.affine
            print()
            show_aff("SRI24 (" + os.path.basename(f)[:18] + ")", sri_aff)
            break
    if sri_aff is None:
        a = nib.load(sri_files[0])
        sri_aff = a.affine
        print("\n  [!] 240x240x155 grid-er SRI24 pawa jayni, prothom ta nilam")
        show_aff("SRI24 (" + os.path.basename(sri_files[0])[:18] + ")", sri_aff)

if pat_aff is not None and sri_aff is not None:
    same = np.sign(pat_aff[0, 0]) == np.sign(sri_aff[0, 0])
    print("\n  >>> x-direction ek rokom?  ", "HA" if same else "NA  <-- GOLMAL")
    if not same:
        print("      Patient file-er affine ar SRI24-er affine ulto dik bolche.")
        print("      Data SRI24 space-e, tai SRI24-er ta thik dhorte hobe.")

print("\n[A2] Mool HCP atlas-e (MNI space) L ar R kothay\n")

atlas_ok = os.path.isdir(ATLAS)
if not atlas_ok:
    print("  [!] Atlas folder pawa jayni:", ATLAS)
else:
    pairs = []
    for f in sorted(glob.glob(os.path.join(ATLAS, "*_L.nii.gz"))):
        r = f[:-9] + "_R.nii.gz"
        if os.path.exists(r):
            pairs.append((f, r))
    print("  L/R jora pawa gelo:", len(pairs))

    use = pairs[:4]
    atlas_sign = []
    for lf, rf in use:
        nm = os.path.basename(lf).replace("_L.nii.gz", "")
        li = nib.load(lf); ri = nib.load(rf)
        lc = centroid_vox(np.asanyarray(li.dataobj).astype(np.float32))
        rc = centroid_vox(np.asanyarray(ri.dataobj).astype(np.float32))
        if lc is None or rc is None:
            continue
        lx = vox2world(li.affine, lc)[0]
        rx = vox2world(ri.affine, rc)[0]
        atlas_sign.append(lx < rx)
        print("    %-30s  L x=%+7.1f   R x=%+7.1f   %s"
              % (nm, lx, rx, "L<R  thik" if lx < rx else "L>R  ULTO"))
    if atlas_sign:
        print("\n  >>> Atlas-er niyom:",
              "L = x negative dike  (RAS, swabhabik)" if all(atlas_sign)
              else "GOLMAL - atlas nijei ososhngoto")

print("\n[A3] Warp korar por patient grid-e L ar R kothay\n")

if not os.path.isdir(TRACT):
    print("  [!] tracts_patient folder pawa jayni:", TRACT)
elif not os.path.exists(REF):
    print("  [!] patient_reference.nii.gz pawa jayni:", REF)
else:
    ref_aff = nib.load(REF).affine
    show_aff("REFERENCE (registration-e ja use holo)", ref_aff)
    print()

    wpairs = []
    for f in sorted(glob.glob(os.path.join(TRACT, "*_L.nii.gz"))):
        r = f[:-9] + "_R.nii.gz"
        if os.path.exists(r):
            wpairs.append((f, r))
    print("  Warped L/R jora:", len(wpairs))
    print()
    print("  %-28s %8s %8s   %s" % ("TRACT", "L vox_i", "R vox_i", "SRI24 onujayi"))
    print("  " + "-" * 64)

    verdicts = []
    for lf, rf in wpairs[:8]:
        nm = os.path.basename(lf).replace("_L.nii.gz", "")
        lc = centroid_vox(np.asanyarray(nib.load(lf).dataobj).astype(np.float32))
        rc = centroid_vox(np.asanyarray(nib.load(rf).dataobj).astype(np.float32))
        if lc is None or rc is None:
            continue
        li, ri = lc[0], rc[0]
        if sri_aff is not None:
            lx = sri_aff[0, 0] * li + sri_aff[0, 3]
            rx = sri_aff[0, 0] * ri + sri_aff[0, 3]
            ok = lx < rx
            verdicts.append(ok)
            tag = "THIK" if ok else "ULTO"
        else:
            tag = "(SRI24 nei)"
        print("  %-28s %8.1f %8.1f   %s" % (nm, li, ri, tag))

    if verdicts:
        print()
        if all(verdicts):
            print("  >>> RAY:  tract gulo THIK pashe boseche.")
            print("      Pilot-e egono jay.")
        elif not any(verdicts):
            print("  >>> RAY:  tract gulo ULTO pashe boseche.")
            print("      11_warp_tracts.py abar chalate hobe, reference-er affine")
            print("      SRI24-er affine die bosiye. Ami code dibo.")
        else:
            print("  >>> RAY:  kichu thik kichu ulto - eta aro gurutor,")
            print("      registration nijei bigre thakte pare.")

print("\n" + LINE)
print("  B.  RECURRENCE LABEL  (3 = enhancing dhore neoa hoyechilo)")
print(LINE + "\n")

vals = {}
n_read = 0
for s in subs[:40]:
    f = os.path.join(s, "recurrence_preop.nii.gz")
    if not os.path.exists(f):
        continue
    a = np.asanyarray(nib.load(f).dataobj)
    u, c = np.unique(a, return_counts=True)
    for k, v in zip(u, c):
        vals[int(k)] = vals.get(int(k), 0) + int(v)
    n_read += 1

print("  %d jon-er recurrence file poralam\n" % n_read)
print("  %-8s %14s" % ("LABEL", "MOT VOXEL"))
for k in sorted(vals):
    print("  %-8d %14d" % (k, vals[k]))

print()
if 4 in vals and 3 not in vals:
    print("  >>> BHUL!  enhancing = 4, kintu code-e 3 lekha ache.")
    print("      06_coverage_all.py-r sob number BHUL. Abar chalate hobe.")
elif 3 in vals and 4 not in vals:
    print("  >>> Label 1/2/3 - code-er dhara thik ache.")
else:
    print("  >>> Oprottashito label. Upor-er list dekhe thik korte hobe.")

print("\n" + LINE)
print("  C.  PLAN FILE BINARY KINA")
print(LINE + "\n")

PLANS = ["standard_plan", "unet_plan", "sbtc_plan", "lmi_plan",
         "gliodil_plan", "pinngbm_plan", "gliomap_plan"]
print("  %-16s %-26s %10s" % ("PLAN", "UNIQUE VALUE", "VOXEL>0"))
for p in PLANS:
    for s in subs:
        f = os.path.join(s, p + ".nii.gz")
        if os.path.exists(f):
            a = np.asanyarray(nib.load(f).dataobj)
            u = np.unique(a)
            txt = str(u[:5].tolist()) + (" ..." if len(u) > 5 else "")
            print("  %-16s %-26s %10d" % (p, txt[:26], int((a > 0).sum())))
            break

print("\n" + LINE)
print("  D.  KON SUBJECT BAAD PORECHHILO  (243 -> 239)")
print(LINE + "\n")

dropped, nofile, kept = [], [], 0
for s in subs:
    nm = os.path.basename(s)
    f = os.path.join(s, "recurrence_preop.nii.gz")
    if not os.path.exists(f):
        nofile.append(nm)
        continue
    a = np.asanyarray(nib.load(f).dataobj)
    if (a == 3).sum() == 0:
        dropped.append(nm)
    else:
        kept += 1

print("  Mot subject             :", len(subs))
print("  recurrence file nei     :", len(nofile), nofile if nofile else "")
print("  enhancing voxel 0 (baad):", len(dropped))
for d in dropped:
    print("      -", d)
print("  Rakha holo              :", kept)
print("\n  >>> Ei naam gulo paper-er exclusion flow-e lekhte hobe.")

print("\n" + LINE)
print("  SHESH.  Puro output ta copy kore amake dao.")
print(LINE)