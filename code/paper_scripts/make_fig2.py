import os
DATA=os.environ.get('GBM_DATA','data'); OUT=os.environ.get('GBM_OUT','out'); os.makedirs(OUT,exist_ok=True)
# Workflow figure for the glioblastoma target-model audit (English labels only).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 7.2, 4.05
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"

BLUE = ("#EAF1FB", "#5B8BD0"); GREEN = ("#E6F5EF", "#2FA27A"); ORANGE = ("#FFF1E6", "#E07B2E")
GREY = ("#F4F4F4", "#9A9A9A"); NAVY = ("#E8ECF7", "#3A55A4")

def box(x, y, w, h, title, body, col, dashed=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06",
                       fc=col[0], ec=col[1], lw=1.2, ls="--" if dashed else "-")
    ax.add_patch(p)
    ax.text(x + 0.09, y + h - 0.09, title, fontsize=7.6, fontweight="bold", va="top", ha="left", color="#111")
    ax.text(x + 0.09, y + h - 0.30, body, fontsize=6.9, va="top", ha="left", color="#222", linespacing=1.28)

def head(x, w, letter, text):
    ax.text(x + w / 2, H - 0.16, f"{letter}  {text}", fontsize=8.4, fontweight="bold", ha="center", va="center", color="#111")

def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.2, color="#555", shrinkA=0, shrinkB=0))

cw = 1.52; gap = 0.30
xs = [0.10 + i * (cw + gap) for i in range(4)]
heads = [("A", "Data"), ("B", "Scores and references"), ("C", "Plans of volume V"), ("D", "Analyses")]
for x, (l, t) in zip(xs, heads): head(x, cw, l, t)

top = H - 0.42; bh = 1.02; g = 0.14
ys = [top - bh, top - 2 * bh - g, top - 3 * bh - 2 * g]

# column A
box(xs[0], ys[0], cw, bh, "PREDICT-GBM release", "243 patients, 3 centres\n235 analysed\n(TUM 137, LUMIERE 58,\nRHUH 40)", BLUE)
box(xs[0], ys[1], cw, bh, "Locked split", "development n = 164\ntest n = 71, locked\nanalysis plans hashed\n(SHA-256)", ORANGE)
box(xs[0], ys[2], cw, bh, "Standard 15-mm plan", "15-mm expansion of the\ntumour core; its voxel\ncount fixes the volume V", GREY)
# column B
box(xs[1], ys[0], cw, bh, "Released models", "U-Net (deep learning)\nLOTI, GliODIL, PINN-GBM\n(biophysical models)", GREEN)
box(xs[1], ys[1], cw, bh, "Anatomy-only model", "logistic regression on\ntumour distances and\ntissue maps; fitted on\ndevelopment, frozen for test", GREEN)
box(xs[1], ys[2], cw, bh, "Distance references", "whole-tumour and core\ndistance; white-matter\nprobability", GREY)
# column C
box(xs[2], ys[0], cw, bh, "Model plans", "single models\nrank fusion\nconsensus count k", NAVY)
box(xs[2], ys[1], cw, bh, "Anatomy-only plan", "top-V voxels by anatomy\nscore; variants: non-linear,\nleave-one-centre-out;\nanatomy + model score", NAVY)
box(xs[2], ys[2], cw, bh, "Core-distance plan", "V voxels nearest to the\ntumour core (equals the\nstandard plan up to ties)", NAVY)
# column D
box(xs[3], ys[0], cw, bh, "Coverage", "enhancing recurrence vs\nstandard and anatomy-only\nplans; equivalence within\n\u00b12 pp; volume at equal\ncoverage", BLUE)
box(xs[3], ys[1], cw, bh, "Ranking", "distance-controlled AUC:\n1-mm rings, shells, inside\nthe tumour", BLUE)
box(xs[3], ys[2], cw, bh, "Sensitivity", "ring width, centres, noise,\nIDH, degenerate maps", GREY, dashed=True)

# arrows between columns (row-wise) and down in column A
for i in range(3):
    for r in range(3):
        if i == 0 and r == 2: continue
        if i == 1 and r == 2: pass
        arrow(xs[i] + cw + 0.02, ys[r] + bh / 2, xs[i + 1] - 0.02, ys[r] + bh / 2)
arrow(xs[0] + cw / 2, ys[0] - 0.01, xs[0] + cw / 2, ys[1] + bh + 0.01)
arrow(xs[0] + cw / 2, ys[1] - 0.01, xs[0] + cw / 2, ys[2] + bh + 0.01)
ax.text(W / 2, 0.12, "Statistics: paired Wilcoxon test, patient bootstrap 95% CI, Holm adjustment; equivalence by 90% CI within \u00b12 pp",
        fontsize=6.9, ha="center", va="center", color="#333", style="italic")
fig.savefig(OUT+"/Fig2_workflow_v3.png", dpi=300)
fig.savefig(OUT+"/Fig2_workflow_v3.pdf")
