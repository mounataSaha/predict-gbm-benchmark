# step5_adaptive_weighting_v1.py
# Step 5b — patient-adaptive weighting of the four model ranks (U-Net, SBTC, GliODIL, PINN-GBM).
# DEVELOPMENT SET ONLY (164 subjects). The test set is never read.
# Needs the per-subject feature cache written by step5_learned_fusion_v1.py (/content/feat) and its
# baselines_dev.csv on Drive. Run with exec() in the SAME Colab runtime (no restart):
#   exec(open('/content/drive/MyDrive/Brain Tumor/Code/Step4_Pilot/step5_adaptive_weighting_v1.py').read(), globals())
#
# Pre-registered design (fixed before running):
#   For each patient, coverage of the top-V plan is computed for every weight vector on the simplex grid
#   (step 1/4 -> 35 vectors, equal weights included). Pre-operative patient descriptors (no recurrence data)
#   predict, per weight vector, the coverage gain over equal weights (ridge, alpha=10, standardised inputs).
#   The weight vector with the largest predicted gain is used; if no predicted gain is > 0, equal weights.
#   CV: the same 5-fold StratifiedKFold (seed 2026, cohort x failure) as Step 4 and the learned fusion.
#   Primary: adaptive vs equal weights on the same candidate voxels (isolates the effect of adaptivity),
#   enhancing coverage, dev out-of-fold. Rank fusion over the whole brain is also reported.
#   Rule: adopt only if diff >= 0.3 pp AND bootstrap 95% CI lower bound > 0, against BOTH equal weights on the
#   candidates and whole-brain rank fusion; otherwise keep rank fusion.
#   Secondary: best fixed weight vector chosen inside each training fold; kNN (k=15) choice; oracle (upper bound).
import json, time, itertools
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = globals().get('ROOT', Path('/content/drive/MyDrive/Brain Tumor'))
FEAT_DIR = globals().get('FEAT_DIR', Path('/content/feat'))
assert FEAT_DIR.is_dir() and any(FEAT_DIR.glob('*_X.npy')), (
    'Feature cache not found. It exists only in the runtime that ran step5_learned_fusion_v1.py — '
    'report this before doing anything else.')
SEED = 2026
FRACS = [0.7, 0.8, 0.9, 1.0, 1.2]
TARGETS = ['enh', 'enh_nec', 'full']               # bit order in the cached label array
MODELS = ['u', 'sbtc', 'gliodil', 'pinngbm']
FEATS_ALL = (['u', 'u_rank', 'sbtc', 'gliodil', 'pinngbm', 'sbtc_rank', 'gliodil_rank', 'pinngbm_rank', 'disagree']
             + [f'sd_{p}' for p in ['standard', 'unet', 'sbtc', 'gliodil', 'pinngbm', 'lmi']]
             + ['d_core', 'd_tumour', 'seg_label', 'wm', 'gm', 'csf', 'tract', 'tract_shuf',
                'p_tumour_ml', 'p_edema_core', 'p_logV'])
FI = {n: i for i, n in enumerate(FEATS_ALL)}        # must match FEATS in step5_learned_fusion_v1.py
RANK_COL = {'u': 'u_rank', 'sbtc': 'sbtc_rank', 'gliodil': 'gliodil_rank', 'pinngbm': 'pinngbm_rank'}

# weight grid: all 4-part compositions of 4 quarters -> 35 vectors
GRID = np.array([c for c in itertools.product(range(5), repeat=4) if sum(c) == 4], float) / 4.0
EQ = int(np.flatnonzero((GRID == 0.25).all(axis=1))[0])
assert len(GRID) == 35

runs = sorted(p for p in (ROOT / 'Results' / 'step5_fusion').glob('fusion_*') if (p / 'baselines_dev.csv').exists())
assert runs, 'baselines_dev.csv from the learned-fusion run not found on Drive.'
BASE = pd.read_csv(runs[-1] / 'baselines_dev.csv').set_index('subject')
split = pd.read_csv(ROOT / 'Results' / 'splits' / 'dev_test_split_v1.csv')
DEV = sorted(split.loc[split['split'] == 'dev', 'subject'])
assert set(BASE.index) == set(DEV), 'baselines do not match the dev set'
dev_tab = split.set_index('subject').loc[DEV]
FAIL = dev_tab['failure'].astype(str).str.lower().eq('true').values
OUTA = ROOT / 'Results' / 'step5_fusion' / f'adaptive_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
OUTA.mkdir(parents=True, exist_ok=True)
print('Outputs ->', OUTA)
print('Using feature cache', FEAT_DIR, '| baselines from', runs[-1].name)

def topsel(score, V):
    idx = np.argpartition(-score, V - 1)[:V]
    sel = np.zeros(score.size, bool); sel[idx] = True
    return sel

# ---------------- A. coverage of every weight vector + pre-operative patient descriptors ----------------
t0 = time.time()
COV = {k: np.full((len(DEV), len(GRID)), np.nan) for k in TARGETS}        # volume 1.0 x V
COVF = {fr: np.full((len(DEV), len(GRID)), np.nan) for fr in FRACS}        # enhancing, all volume fractions
DESC = []
for i, s in enumerate(DEV):
    X = np.load(FEAT_DIR / f'{s}_X.npy', mmap_mode='r')
    assert X.shape[1] == len(FEATS_ALL), f'{s}: cached feature columns {X.shape[1]} != {len(FEATS_ALL)}'
    lab = np.load(FEAT_DIR / f'{s}_meta.npz')['lab']
    R = np.stack([np.asarray(X[:, FI[RANK_COL[m]]], np.float64) for m in MODELS], axis=1)
    avail = ~np.isnan(R).any(axis=0)
    assert avail.all(), f'{s}: missing model rank {np.array(MODELS)[~avail]}'
    V = int(BASE.loc[s, 'V'])
    tg = {k: ((lab >> b) & 1).astype(bool) for b, k in enumerate(TARGETS)}
    n = {k: BASE.loc[s, f'n_{k}'] for k in TARGETS}
    S = R @ GRID.T                                                         # (n_cand, 35)
    for c in range(len(GRID)):
        for fr in FRACS:
            sel = topsel(S[:, c], max(1, int(round(fr * V))))
            if fr == 1.0:
                for k in TARGETS:
                    COV[k][i, c] = (tg[k] & sel).sum() / n[k] if n[k] else np.nan
            COVF[fr][i, c] = (tg['enh'] & sel).sum() / n['enh'] if n['enh'] else np.nan
    # descriptors from pre-operative inputs only (model maps, distances, tumour size)
    dcore = np.asarray(X[:, FI['d_core']], np.float64)
    tops = [topsel(R[:, j], V) for j in range(4)]
    d = {'p_tumour_ml': float(X[0, FI['p_tumour_ml']]), 'p_edema_core': float(X[0, FI['p_edema_core']]),
         'p_logV': float(X[0, FI['p_logV']])}
    for j, m in enumerate(MODELS):
        d[f'mean_dcore_{m}'] = float(dcore[tops[j]].mean())                   # how far each model's plan reaches
        d[f'frac_far20_{m}'] = float((dcore[tops[j]] > 20).mean())
    for a, b in itertools.combinations(range(4), 2):
        d[f'dice_{MODELS[a]}_{MODELS[b]}'] = float(2 * (tops[a] & tops[b]).sum() / (2 * V))
    d['mean_disagree_eq'] = float(np.asarray(X[:, FI['disagree']])[topsel(S[:, EQ], V)].mean())
    DESC.append(d)
    if (i + 1) % 40 == 0:
        print(f'  {i+1}/{len(DEV)} subjects  {(time.time()-t0)/60:.1f} min')
D = pd.DataFrame(DESC, index=DEV)
print(f'Coverage grid done in {(time.time()-t0)/60:.1f} min')

# sanity check: equal weights inside the candidate set vs rank fusion over the whole filled brain
eqdiff = np.abs(COV['enh'][:, EQ] - BASE.loc[DEV, 'rank_fusion|1.0|enh'].values)
print(f'Equal weights (candidates) vs rank-fusion baseline (whole brain): max |diff| = {np.nanmax(eqdiff):.2e}, '
      f'subjects differing: {(eqdiff > 1e-12).sum()}')
pd.DataFrame(COV['enh'], index=DEV, columns=[str(tuple(w)) for w in GRID]).to_csv(OUTA / 'coverage_grid_enh.csv')
D.to_csv(OUTA / 'patient_descriptors.csv')

# ---------------- B. out-of-fold choice of weights ----------------
strata = (dev_tab['cohort'] + '_' + dev_tab['failure'].astype(str)).values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
Y = COV['enh'] - COV['enh'][:, [EQ]]                       # gain over equal weights, per weight vector
choice = {'adaptive_ridge': np.full(len(DEV), -1), 'fixed_best': np.full(len(DEV), -1), 'knn15': np.full(len(DEV), -1)}
for f, (tr, te) in enumerate(skf.split(DEV, strata)):
    sc = StandardScaler().fit(D.values[tr]); Xtr, Xte = sc.transform(D.values[tr]), sc.transform(D.values[te])
    pred = Ridge(alpha=10.0).fit(Xtr, Y[tr]).predict(Xte)                # (n_te, 35)
    best = pred.argmax(axis=1)
    choice['adaptive_ridge'][te] = np.where(pred.max(axis=1) > 0, best, EQ)
    choice['fixed_best'][te] = int(np.nanmean(COV['enh'][tr], axis=0).argmax())
    dist = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    nn = np.argsort(dist, axis=1)[:, :15]
    choice['knn15'][te] = np.array([np.nanmean(COV['enh'][tr][nn_i], axis=0).argmax() for nn_i in nn])
    print(f'  fold {f}: fixed best weights {GRID[choice["fixed_best"][te[0]]]}, '
          f'adaptive picks non-equal for {(choice["adaptive_ridge"][te] != EQ).sum()}/{len(te)}')

rows = []
for j, s in enumerate(DEV):
    r = {'subject': s, 'cohort': dev_tab.loc[s, 'cohort'], 'failure': bool(FAIL[j])}
    for name, ch in choice.items():
        r[f'{name}_weights'] = '(' + ', '.join(f'{x:.2f}' for x in GRID[ch[j]]) + ')'
        for k in TARGETS:
            r[f'{name}|1.0|{k}'] = COV[k][j, ch[j]]
        for fr in FRACS:
            r[f'{name}|{fr}|enh_vc'] = COVF[fr][j, ch[j]]
    r['oracle|1.0|enh'] = np.nanmax(COV['enh'][j])
    for k in TARGETS:
        r[f'equal_cand|1.0|{k}'] = COV[k][j, EQ]
    rows.append(r)
T = pd.DataFrame(rows).set_index('subject').join(BASE.drop(columns=[c for c in ['cohort', 'failure'] if c in BASE]))
T.to_csv(OUTA / 'per_subject_adaptive.csv')

# ---------------- C. statistics ----------------
def boot(dd, n=4000, seed=0):
    rr = np.random.default_rng(seed); idx = rr.integers(0, dd.size, (n, dd.size)); m = dd[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def compare(a, ref, mask, grp):
    q = T[mask][[a, ref]].dropna()
    dd = 100 * (q[a] - q[ref]).values
    p = wilcoxon(q[a], q[ref]).pvalue if np.any(dd != 0) else 1.0
    lo, hi = boot(dd)
    return {'plan': a, 'reference': ref, 'group': grp, 'n': len(q), 'mean_%': 100 * q[a].mean(), 'ref_%': 100 * q[ref].mean(),
            'diff_pp': dd.mean(), 'ci_low': lo, 'ci_high': hi, 'pct_better': 100 * (dd > 0).mean(),
            'pct_worse': 100 * (dd < 0).mean(), 'p': p}

groups = [('all', np.ones(len(T), bool)), ('failure', T.failure.values)] + \
         [(c, (T.cohort == c).values) for c in ['TUM', 'LUMIERE', 'RHUH']]
out = []
for k in TARGETS:
    for a in [f'{n}|1.0|{k}' for n in choice] + ([f'oracle|1.0|{k}'] if k == 'enh' else []):
        for ref in ['equal_cand', 'rank_fusion', 'dataset_unet', 'unet_same_rule', 'dataset_standard']:
            for g, m in groups:
                if k != 'enh' and g not in ('all', 'failure'):
                    continue
                out.append({**compare(a, f'{ref}|1.0|{k}', m, g), 'target': k})
CMP = pd.DataFrame(out); CMP.to_csv(OUTA / 'compare_adaptive.csv', index=False)
pd.set_option('display.width', 250)
show = ['plan', 'reference', 'group', 'n', 'mean_%', 'ref_%', 'diff_pp', 'ci_low', 'ci_high', 'pct_better', 'pct_worse', 'p']
print('\n=== PRIMARY: adaptive weighting vs rank fusion and references (enhancing, dev OOF) ===')
print(CMP[(CMP.target == 'enh') & CMP.group.isin(['all', 'failure'])][show].round(3).to_string(index=False))
print('\n=== Per cohort (enhancing, vs equal weights) ===')
print(CMP[(CMP.target == 'enh') & (CMP.reference == 'equal_cand|1.0|enh') & CMP.group.isin(['TUM', 'LUMIERE', 'RHUH'])][show].round(3).to_string(index=False))
print('\n=== Other targets (all subjects, vs equal weights) ===')
print(CMP[(CMP.target != 'enh') & (CMP.reference.str.startswith('equal_cand')) & (CMP.group == 'all')][show].round(3).to_string(index=False))
print('\n=== Volume curve (enhancing %, dev) ===')
vc = pd.DataFrame({fr: {'adaptive_ridge': 100 * T[f'adaptive_ridge|{fr}|enh_vc'].mean(),
                        'rank_fusion': 100 * BASE.loc[DEV, f'rank_fusion|{fr}|enh'].mean(),
                        'unet_same_rule': 100 * BASE.loc[DEV, f'unet_same_rule|{fr}|enh'].mean()} for fr in FRACS}).T
print(vc.round(2).to_string()); vc.to_csv(OUTA / 'volume_curve_adaptive.csv')
print('\nWeights chosen by adaptive (count):'); print(T['adaptive_ridge_weights'].value_counts().head(8).to_string())

pr = CMP[(CMP.plan == 'adaptive_ridge|1.0|enh') & (CMP.reference == 'equal_cand|1.0|enh') & (CMP.group == 'all')].iloc[0]
pw = CMP[(CMP.plan == 'adaptive_ridge|1.0|enh') & (CMP.reference == 'rank_fusion|1.0|enh') & (CMP.group == 'all')].iloc[0]
if pr.diff_pp >= 0.3 and pr.ci_low > 0 and pw.diff_pp >= 0.3 and pw.ci_low > 0:
    decision = 'ADOPT ADAPTIVE WEIGHTING: >= 0.3 pp over equal weights and rank fusion, both CIs above 0. Next: freeze and single locked test run.'
else:
    decision = 'KEEP RANK FUSION: adaptive weighting does not beat equal weights and rank fusion by >= 0.3 pp with CIs above 0.'
print('\nDECISION:', decision)
meta = {'script': 'step5_adaptive_weighting_v1.py', 'grid': GRID.tolist(), 'ridge_alpha': 10.0, 'knn_k': 15,
        'descriptors': list(D.columns), 'baselines_from': runs[-1].name, 'n_dev': len(DEV), 'test_set_evaluated': False,
        'equal_vs_rank_fusion_max_diff': float(np.nanmax(eqdiff)), 'decision': decision}
(OUTA / 'run_meta.json').write_text(json.dumps(meta, indent=2))
print('\nSaved:', [p.name for p in sorted(OUTA.iterdir())])
