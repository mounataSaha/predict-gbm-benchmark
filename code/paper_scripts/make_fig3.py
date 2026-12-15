import os
DATA=os.environ.get('GBM_DATA','data'); OUT=os.environ.get('GBM_OUT','out'); os.makedirs(OUT,exist_ok=True)
# Fig. 3 v2: equal-volume coverage incl. the anatomy-only plan (patient-level percentile bootstrap)
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv(DATA+'/p4_per_patient.csv')
rows = [('Standard (15 mm)','standard','s','#999999'),
        ('U-Net (published plan)','unet_published_table5','o','#1a1a1a'),
        ('U-Net','unet_table5','o','#1a1a1a'),
        ('LOTI','sbtc_table5','o','#1a1a1a'),
        ('GliODIL','gliodil_table5','o','#1a1a1a'),
        ('PINN-GBM','pinngbm_table5','o','#1a1a1a'),
        ('Rank fusion','rank_fusion_table5','D','#2a7de1'),
        ('Anatomy-only','anat|1.00','D','#e8742a')]
rng = np.random.default_rng(20261214)
def ci(x, B=10000):
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1); return np.percentile(m, [2.5, 97.5])
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(2, 2, figsize=(10, 5.9))
panels = [('Development (n = 164)', 'dev', False), ('Test (n = 71)', 'test', False),
          ('Development, failure group (n = 32)', 'dev', True), ('Test, failure group (n = 13)', 'test', True)]
out = []
for ax, (title, sp, fail), lab in zip(axs.ravel(), panels, 'abcd'):
    x = d[(d.split == sp) & ((d.failure) if fail else True)]
    std_mean = None
    for i, (name, col, mk, c) in enumerate(rows):
        v = x[col].values * 100; m = v.mean(); lo, hi = ci(v)
        if col == 'standard': std_mean = m
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle='butt', zorder=2)
        ax.plot(m, i, mk, color=c, ms=7, mec='white', mew=0.8, zorder=3)
        ax.text(hi + (1.0 if not fail else 1.0), i, f'{m:.1f}', va='center', fontsize=8.5, color='#666666')
        out.append((sp, fail, name, round(m, 2), round(lo, 2), round(hi, 2)))
    ax.axvline(std_mean, color='#999999', ls='--', lw=1, zorder=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows] if sp == 'dev' else [])
    ax.invert_yaxis(); ax.grid(axis='x', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
    ax.set_title(title, loc='left', fontsize=10); ax.text(-0.02 if sp=='test' else -0.5, 1.08, lab, transform=ax.transAxes, fontweight='bold', fontsize=12) if False else None
    if fail: ax.set_xlabel('Enhancing recurrence covered (%, mean, 95% CI)')
    ax.set_xlim(66, 92) if not fail else ax.set_xlim(0, 52)
    if not fail: ax.set_xticks([70, 75, 80, 85, 90])
fig.tight_layout(h_pad=2.2, w_pad=1.5)
for ax, l in zip(axs.ravel(), 'abcd'):
    p = ax.get_position(); fig.text(p.x0 - (0.155 if ax in (axs[0,0], axs[1,0]) else 0.03), p.y1 + 0.03, l, fontweight='bold', fontsize=13)
# Methods: Fig3_coverage_v2
# 1. Per-patient coverage of enhancing recurrence by each plan at the volume of the standard plan (p4_per_patient.csv).
# 2. Mean over patients with a 95% percentile bootstrap CI (10,000 resamples of patients).
# 3. Failure group = standard-plan coverage < 50%.
fig.savefig(OUT+'/Fig3_coverage_v2.png', dpi=200)
fig.savefig(OUT+'/Fig3_coverage_v2.pdf')
pd.DataFrame(out, columns=['split','failure','plan','mean','lo','hi']).to_csv(OUT+'/fig3_values.csv', index=False)
print(pd.DataFrame(out).to_string())
