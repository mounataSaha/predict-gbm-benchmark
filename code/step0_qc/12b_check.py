# -*- coding: utf-8 -*-
"""
12b_check.py  -  JACHAI ONLY. Kono file bodlabe na.
"""

import os, glob
import numpy as np
import nibabel as nib

DATA  = r"D:\brain_tumor_project\predict_gbm"
OUT   = r"D:\brain_tumor_project\results"
REF   = os.path.join(OUT, "patient_reference.nii.gz")
SRI_ROOT = r"C:\Users\LENOVO\Downloads\Brain Tumor Data"

LINE = "=" * 68
subs = sorted(d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d))

print(LINE)
print("  A.  SRI24 KHUJE L/R RAY")
print(LINE + "\n")

allnii = glob.glob(os.path.join(SRI_ROOT, "**", "*.nii.gz"), recursive=True) + \
         glob.glob(os.path.join(SRI_ROOT, "**", "*.nii"), recursive=True)
sri = sorted(p for p in allnii if "sri24" in p.lower())
print("  SRI24 file pawa gelo:", len(sri))
for p in sri[:12]:
    try:
        a = nib.load(p)
        print("    %-44s %s  x-dir=%+.0f" %
              (os.path.relpath(p, SRI_ROOT)[:44], str(a.shape), a.affine[0, 0]))
    except Exception as e:
        print("    ", os.path.basename(p), "<read fail>", e)

sri_aff, sri_path = None, None
for p in sri:
    try:
        a = nib.load(p)
    except Exception:
        continue
    if a.shape[:3] == (240, 240, 155) and "label" not in p.lower():
        sri_aff, sri_path = a.affine, p
        break
if sri_aff is None and sri:
    a = nib.load(sri[0]); sri_aff, sri_path = a.affine, sri[0]

if sri_aff is None:
    print("\n  [!] Ekhono pawa jayni. SRI_ROOT thik kore dao.")
else:
    print("\n  Beche nilam:", os.path.relpath(sri_path, SRI_ROOT))
    print("  affine x-dir = %+.0f,  offset x = %.1f" % (sri_aff[0, 0], sri_aff[0, 3]))
    print()
    if sri_aff[0, 0] > 0:
        print("  >>> SRI24-e voxel index barle x BARE  =>  +i = DAN")
        print("      Amader reference-o +i = Dan dhorechilo.")
        print("      RAY:  tract gulo THIK ache. Egono jay.")
    else:
        print("  >>> SRI24-e voxel index barle x KOME  =>  +i = BAM")
        print("      Kintu amader reference +i = Dan dhorechilo.")
        print("      RAY:  tract gulo ULTO. Abar warp korte hobe.")

    if os.path.exists(REF):
        try:
            s = np.squeeze(np.asanyarray(nib.load(sri_path).dataobj).astype(np.float32))
            r = np.asanyarray(nib.load(REF).dataobj).astype(np.float32)
            if s.shape == r.shape:
                m = (s > 0) & (r > 0)
                def cc(a, b):
                    a = a[m]; b = b[m]
                    a = a - a.mean(); b = b - b.mean()
                    return float((a * b).sum() / np.sqrt((a*a).sum() * (b*b).sum()))
                asis = cc(s, r)
                flip = cc(s, r[::-1, :, :])
                print()
                print("  Reference vs SRI24 mil:")
                print("    jemon ache : %.4f" % asis)
                print("    x ulto kore: %.4f" % flip)
                print("    >>> %s" % ("jemon ache - bhalo mil (index milche)"
                                      if asis > flip else
                                      "ULTO kore bhalo mil - SOTORKO"))
            else:
                print("\n  (shape mile na: SRI24 %s vs REF %s)" % (s.shape, r.shape))
        except Exception as e:
            print("\n  (mil mapa gelo na:", e, ")")

print("\n" + LINE)
print("  B.  PROTTEK SUBJECT-ER PLAN VOLUME")
print(LINE + "\n")

PLANS = ["standard_plan", "unet_plan", "sbtc_plan", "lmi_plan",
         "gliodil_plan", "pinngbm_plan", "gliomap_plan"]
ratios = {p: [] for p in PLANS}
vols   = {p: [] for p in PLANS}

for s in subs:
    f0 = os.path.join(s, "standard_plan.nii.gz")
    if not os.path.exists(f0):
        continue
    v0 = int((np.asanyarray(nib.load(f0).dataobj) > 0).sum())
    if v0 == 0:
        continue
    for p in PLANS:
        f = os.path.join(s, p + ".nii.gz")
        if not os.path.exists(f):
            continue
        v = int((np.asanyarray(nib.load(f).dataobj) > 0).sum())
        vols[p].append(v)
        ratios[p].append(v / v0)

print("  %-16s %5s %11s %8s %8s %8s %8s" %
      ("PLAN", "n", "MEAN VOX", "RATIO", "MIN", "MAX", ">1.05 %"))
print("  " + "-" * 70)
for p in PLANS:
    r = ratios[p]
    if not r:
        continue
    r = np.array(r)
    print("  %-16s %5d %11.0f %8.3f %8.3f %8.3f %7.0f%%" %
          (p, len(r), np.mean(vols[p]), r.mean(), r.min(), r.max(),
           100.0 * (r > 1.05).mean()))

print("\n  ratio = oi plan-er volume / standard_plan-er volume (eki subject-e)")
print("  1.000 mane ekdom soman. 1.05-er beshi mane volume beshi => tulona unfair.")

print("\n" + LINE)
print("  C.  LABEL 1/2/3/4 CHOBI")
print(LINE + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pick = None
for s in subs:
    f = os.path.join(s, "recurrence_preop.nii.gz")
    if os.path.exists(f):
        a = np.asanyarray(nib.load(f).dataobj)
        if (a == 4).sum() > 1000 and (a == 3).sum() > 500:
            pick = s
            break

if pick is None:
    print("  [!] upojukto subject pawa jayni")
else:
    nm = os.path.basename(pick)
    rec = np.asanyarray(nib.load(os.path.join(pick, "recurrence_preop.nii.gz")).dataobj)
    t1f = glob.glob(os.path.join(pick, "*t1c*.nii.gz"))
    t1f = [f for f in t1f if "mask" not in f.lower()]
    t1 = np.asanyarray(nib.load(t1f[0]).dataobj).astype(float) if t1f else np.zeros_like(rec, float)
    z = int(np.argmax((rec == 4).sum(axis=(0, 1))))

    fig, ax = plt.subplots(1, 5, figsize=(22, 5))
    ax[0].imshow(np.rot90(t1[:, :, z]), cmap="gray"); ax[0].set_title("T1c  z=%d" % z)
    names = {1: "1 = necrotic?", 2: "2 = edema?", 3: "3 = ENHANCING?", 4: "4 = CAVITY?"}
    for k, lab in enumerate([1, 2, 3, 4], start=1):
        ax[k].imshow(np.rot90(t1[:, :, z]), cmap="gray")
        m = np.rot90((rec[:, :, z] == lab).astype(float))
        ax[k].imshow(np.ma.masked_where(m == 0, m), cmap="autumn", alpha=0.7)
        ax[k].set_title("%s\n%d vox" % (names[lab], int((rec == lab).sum())))
    for a_ in ax:
        a_.axis("off")
    plt.suptitle("Subject: " + nm)
    plt.tight_layout()
    png = os.path.join(OUT, "label_qc.png")
    plt.savefig(png, dpi=110)
    print("  Chobi:", png)
    print("  Subject:", nm, " slice z =", z)
    print()
    print("  >>> Chobi ta khulo. Dekho:")
    print("      label 4 ki ekta boro gol kalo gorto (resection cavity)?")
    print("      label 3 ki tar charpashe sada ring (enhancing tumor)?")

print("\n" + LINE)
print("  SHESH. Output + label_qc.png duto-i pathao.")
print(LINE)