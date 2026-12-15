import os
DATA=os.environ.get('GBM_DATA','data'); OUT=os.environ.get('GBM_OUT','out'); os.makedirs(OUT,exist_ok=True)
# Fig. 6: per-patient AUC (mean, 95% bootstrap CI) of each score, from exp1_scores.csv.
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv(DATA+"/exp1_scores.csv")
rows = [  # (score id, label, colour, marker)
    ("dist",        "Distance to whole tumour", "#6b6b6b", "s"),
    ("dcore",       "Distance to tumour core",  "#2f2f2f", "D"),
    ("wm",          "White-matter probability", "#a8a8a8", "s"),
    ("anat",        "Anatomy-only model",       "#00a37a", "D"),
    ("unet",        "U-Net",                    "#f07a2e", "o"),
    ("sbtc",        "LOTI",                     "#8e6bbf", "o"),
    ("gliodil",     "GliODIL",                  "#d9a21b", "o"),
    ("pinngbm",     "PINN-GBM",                 "#c0507a", "o"),
    ("rank_fusion", "Rank fusion",              "#1f6fd6", "o"),
    ("k",           "Consensus count k",        "#7fa6d6", "o"),
]
panels = [("ring", "dev", "a  1-mm rings, development"), ("ring", "test", "b  1-mm rings, test"),
          ("shell", "dev", "c  Distance shells, development"), ("shell", "test", "d  Distance shells, test")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), sharey=True)
for ax, (reg, sp, title) in zip(axes.ravel(), panels):
    g = d[(d.region == reg) & (d.split == sp)].set_index("score")
    for i, (sid, lab, col, mk) in enumerate(rows):
        r = g.loc[sid]
        y = len(rows) - 1 - i
        ax.errorbar(r.mean_auc, y, xerr=[[r.mean_auc - r.ci_low], [r.ci_high - r.mean_auc]],
                    fmt=mk, color=col, ms=4.5, lw=1.2, capsize=2)
    ax.axvline(0.5, color="#999999", lw=0.8, ls="--")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5)
    n = int(g.iloc[0].n)
    ax.text(0.99, 0.02, f"n = {n}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1])
    ax.set_xlabel("Per-patient AUC")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    lo = min(d[(d.region == reg)].ci_low[d.score.isin([r[0] for r in rows])].min(), 0.47)
    ax.set_xlim(0.45, 0.82 if reg == "shell" else 0.76)
fig.tight_layout()
fig.savefig(OUT+"/Fig6_ranking_beyond_distance_v2.png", dpi=300)
fig.savefig(OUT+"/Fig6_ranking_beyond_distance_v2.pdf")
print(d[(d.region=="shell")].groupby("split").n.first().to_dict(), d[(d.region=="ring")].groupby("split").n.first().to_dict())
