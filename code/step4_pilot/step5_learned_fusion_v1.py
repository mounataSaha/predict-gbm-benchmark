# step5_learned_fusion_v1.py
# Step 5 — learned iso-volumetric fusion of U-Net + biophysical growth models + anatomy/tract features.
# DEVELOPMENT SET ONLY (164 subjects). The test set is never read.
# Run with exec() after step5_run_fresh_v2.py (uses DATA, DEV, load, sigmoid, topv, cohort_of, fail_of,
# SUP_T, P_T, ROOT, log, split).
#
# Design (locked before running):
#   per-voxel features -> gradient-boosted trees (fixed hyper-parameters, no tuning) -> out-of-fold score
#   -> plan = top-V voxels (V = dataset standard_plan voxel count), the same rule used for every plan.
#   Target: enhancing recurrence (label 3) inside the unfilled t1c_bet_mask (rule of 21_baseline.py).
#   CV: 5-fold StratifiedKFold seed 2026 on cohort x failure (identical folds to the Step 4 pilot).
#   Primary comparison: dataset unet_plan. Secondary: rank fusion, same-rule U-Net, standard plan.
#   Ablations: no tract, no growth models, no plan distances, U-Net + anatomy only, shuffled tract control.
#   Extras: leave-one-centre-out and coverage at 0.7/0.8/0.9/1.0/1.2 x V.
# Resume after a disconnect: set FUSION_OUT = '<the Drive folder printed at the start>' before exec;
# finished (variant, fold) results found there are skipped.
import time, json, gc
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.stats import rankdata, wilcoxon
from sklearn.model_selection import StratifiedKFold

# ---------------- configuration ----------------
FEAT_VERSION = 'v1'
FEAT_DIR = Path('/content/feat') if Path('/content').exists() else Path('feat')
FEAT_DIR.mkdir(exist_ok=True)
R_CAND = 40.0                      # mm; scored candidate voxels = filled brain within this distance of the tumour
N_POS, N_NEAR, N_FAR = 10_000, 15_000, 5_000   # training samples per patient (positives, negatives <=30 mm, >30 mm)
NEAR_MM = 30.0
FRACS = [0.7, 0.8, 0.9, 1.0, 1.2]
RECDEF = {'enh': [3], 'enh_nec': [1, 3], 'full': [1, 2, 3]}
PLAN_DIST = ['standard', 'unet', 'sbtc', 'gliodil', 'pinngbm', 'lmi']    # GlioMap excluded (112/243 only)
GROWTH = ['sbtc', 'gliodil', 'pinngbm']
SEED = 2026
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=200,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8)

if 'FUSION_OUT' in globals() and FUSION_OUT:
    OUTF = Path(FUSION_OUT)
    assert OUTF.is_dir(), f'FUSION_OUT does not exist: {OUTF}'
else:
    OUTF = ROOT / 'Results' / 'step5_fusion' / f'fusion_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    OUTF.mkdir(parents=True, exist_ok=True)
(OUTF / 'parts').mkdir(exist_ok=True)
log(f'Learned fusion outputs -> {OUTF}')

# ---------------- model backend ----------------
try:
    import lightgbm as lgb
    BACKEND = f'lightgbm {lgb.__version__}'
    def make_model():
        return lgb.LGBMClassifier(**HP, random_state=SEED, n_jobs=-1, verbose=-1)
except ImportError:          # fallback with the same tree budget; recorded in the run metadata
    from sklearn.ensemble import HistGradientBoostingClassifier
    BACKEND = 'sklearn HistGradientBoostingClassifier (lightgbm not installed)'
    def make_model():
        return HistGradientBoostingClassifier(max_iter=HP['n_estimators'], learning_rate=HP['learning_rate'],
                                              max_leaf_nodes=HP['num_leaves'], min_samples_leaf=HP['min_child_samples'],
                                              early_stopping=False, random_state=SEED)
log(f'Model backend: {BACKEND}')

# ---------------- helpers ----------------
def pct_rank(x):
    # per-patient percentile rank in (0,1]; ties share the average rank (same as the feasibility check)
    return rankdata(x, method='average') / x.size

def tract_prior(w, b):
    # T = max_k w_k * P_k at flat voxel indices b (same as step4_pilot_partB_v3.py)
    pos_b = np.clip(np.searchsorted(SUP_T, b), 0, SUP_T.size - 1)
    hit_b = SUP_T[pos_b] == b
    rows_b = pos_b[hit_b]
    acc = np.zeros(rows_b.size, np.float32)
    for k in range(P_T.shape[0]):
        if w[k] > 0:
            np.maximum(acc, w[k] * P_T[k, rows_b].astype(np.float32), out=acc)
    T = np.zeros(b.size, np.float32); T[hit_b] = acc
    return T

def tract_w(tumour_flat):
    pos_t = np.clip(np.searchsorted(SUP_T, tumour_flat), 0, SUP_T.size - 1)
    hit_t = SUP_T[pos_t] == tumour_flat
    return P_T[:, pos_t[hit_t]].astype(np.float32).sum(axis=1) / max(tumour_flat.size, 1)

def bbox_slices(mask, pad=2):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - pad, 0); hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    return tuple(slice(a, c) for a, c in zip(lo, hi))

def top_sel(score, V):
    idx, tie = topv(score, V)
    sel = np.zeros(score.size, bool); sel[idx] = True
    return sel, tie

def get_pred(d, name, shape):
    f = d / f'{name}_pred.nii.gz'
    if not f.exists():
        return None
    a = load(f)
    return a.astype(np.float64) if a.shape == shape else None

# Shuffled tract control: identical donor permutation to the Step 4 pilot
perm_rng = np.random.default_rng(2026)
while True:
    perm = perm_rng.permutation(len(DEV))
    if not np.any(perm == np.arange(len(DEV))):
        break
DONOR = {DEV[i]: DEV[perm[i]] for i in range(len(DEV))}
W_OWN = {s: tract_w(np.flatnonzero(np.isin(np.rint(load(DATA / s / 'tumor_seg.nii.gz')), [1, 2, 3]).ravel())) for s in DEV}

FEATS = (['u', 'u_rank'] + [f'{m}' for m in GROWTH] + [f'{m}_rank' for m in GROWTH] + ['disagree']
         + [f'sd_{p}' for p in PLAN_DIST] + ['d_core', 'd_tumour', 'seg_label', 'wm', 'gm', 'csf', 'tract', 'tract_shuf',
            'p_tumour_ml', 'p_edema_core', 'p_logV'])
FI = {n: i for i, n in enumerate(FEATS)}
ANAT = ['d_core', 'd_tumour', 'seg_label', 'wm', 'gm', 'csf', 'p_tumour_ml', 'p_edema_core', 'p_logV']
FULL = [f for f in FEATS if f != 'tract_shuf']
VARIANTS = {
    'full': FULL,
    'A1_no_tract': [f for f in FULL if f != 'tract'],
    'A2_no_growth': [f for f in FULL if not (any(f.startswith(m) for m in GROWTH) or f in ('disagree', 'sd_sbtc',
                     'sd_gliodil', 'sd_pinngbm', 'sd_lmi'))],
    'A3_no_plan_dist': [f for f in FULL if not f.startswith('sd_')],
    'A4_unet_anat': ['u', 'u_rank', 'sd_unet'] + ANAT,
    'C_shuffled_tract': [f if f != 'tract' else 'tract_shuf' for f in FULL],
}

# ---------------- A. per-subject features + baselines (cached on local disk) ----------------
def build_subject(s):
    d = DATA / s
    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    shape = brain.shape
    brain_f = binary_fill_holes(brain)
    b = np.flatnonzero(brain_f)
    in_brain = brain.ravel()[b]
    rec = np.rint(load(d / 'recurrence_preop.nii.gz')).ravel()[b]
    targets = {k: np.isin(rec, v) & in_brain for k, v in RECDEF.items()}
    seg = np.rint(load(d / 'tumor_seg.nii.gz'))
    tum = np.isin(seg, [1, 2, 3]); assert tum.any(), f'{s}: empty tumour'
    core = np.isin(seg, [1, 3])
    if not core.any():
        core = tum
    plans = {}
    for p in ['standard', 'unet', 'sbtc', 'gliodil', 'pinngbm', 'lmi', 'gliomap']:
        f = d / f'{p}_plan.nii.gz'
        if f.exists():
            plans[p] = load(f) > 0
    V = int(plans['standard'].sum())

    # distances (1 mm isotropic SRI24 grid) on a crop that contains the brain, tumour and every plan
    union = brain_f | tum
    for p in PLAN_DIST:
        if p in plans:
            union |= plans[p]
    sl = bbox_slices(union)
    bb = np.unravel_index(b, shape)
    loc = tuple(bi - s_.start for bi, s_ in zip(bb, sl))
    def edt_out(m):          # distance to the nearest voxel of m (0 inside m)
        return distance_transform_edt(~m[sl])[loc].astype(np.float32)
    d_core, d_tum = edt_out(core), edt_out(tum)
    sd = {}
    for p in PLAN_DIST:
        if p in plans and plans[p].any():
            sd[p] = edt_out(plans[p]) - distance_transform_edt(plans[p][sl])[loc].astype(np.float32)
        else:
            sd[p] = np.full(b.size, np.nan, np.float32)

    # model scores over the filled brain
    logit = load(d / 'unet_pred.nii.gz').astype(np.float64)
    U = sigmoid(logit.ravel()[b])
    sc = {'u': U}
    for m in GROWTH:
        a = get_pred(d, m, shape)
        sc[m] = a.ravel()[b] if a is not None else None
    ranks = {m: (pct_rank(v) if v is not None else None) for m, v in sc.items()}
    avail = [m for m in ['u'] + GROWTH if ranks[m] is not None]
    rank_fusion = np.mean([ranks[m] for m in avail], axis=0)
    disagree = np.std([ranks[m] for m in avail], axis=0)

    # baselines on the full filled brain (identical rule to the feasibility check)
    base = {'subject': s, 'V': V, 'n_models_fused': len(avail)}
    for k, t in targets.items():
        base[f'n_{k}'] = int(t.sum())
    for name, score in [('unet_same_rule', U), ('rank_fusion', rank_fusion)]:
        for fr in FRACS:
            sel, tie = top_sel(score, max(1, int(round(fr * V))))
            for k, t in targets.items():
                base[f'{name}|{fr}|{k}'] = (t & sel).sum() / t.sum() if t.sum() else np.nan
            if fr == 1.0:
                base[f'tie_{name}'] = tie
    for p, m in plans.items():
        mb = m.ravel()[b]
        for k, t in targets.items():
            base[f'dataset_{p}|1.0|{k}'] = (t & mb).sum() / t.sum() if t.sum() else np.nan
        base[f'volratio_dataset_{p}'] = mb.sum() / V

    # candidate voxels: within R_CAND mm of the tumour; widened if they cannot hold 1.3 x max fraction x V
    r = R_CAND
    while (d_tum <= r).sum() < 1.3 * max(FRACS) * V and r < 300:
        r += 10.0
    cand = d_tum <= r
    base['cand_radius_mm'] = r
    base['cand_n'] = int(cand.sum())
    for k, t in targets.items():
        base[f'cand_ceiling_{k}'] = (t & cand).sum() / t.sum() if t.sum() else np.nan

    n_tum = int(tum.sum()); n_core13 = int(np.isin(seg, [1, 3]).sum()); n_ed = int((seg == 2).sum())
    wm = load(d / 'wm_pbmap.nii.gz').astype(np.float32).ravel()[b]
    gm = load(d / 'gm_pbmap.nii.gz').astype(np.float32).ravel()[b]
    csf = load(d / 'csf_pbmap.nii.gz').astype(np.float32).ravel()[b]
    col = {
        'u': U, 'u_rank': ranks['u'], 'disagree': disagree,
        'd_core': d_core, 'd_tumour': d_tum, 'seg_label': seg.ravel()[b], 'wm': wm, 'gm': gm, 'csf': csf,
        'tract': tract_prior(W_OWN[s], b), 'tract_shuf': tract_prior(W_OWN[DONOR[s]], b),
        'p_tumour_ml': np.full(b.size, n_tum / 1000.0), 'p_edema_core': np.full(b.size, n_ed / max(n_core13, 1)),
        'p_logV': np.full(b.size, np.log(V)),
    }
    for m in GROWTH:
        col[m] = sc[m] if sc[m] is not None else np.full(b.size, np.nan)
        col[f'{m}_rank'] = ranks[m] if ranks[m] is not None else np.full(b.size, np.nan)
    for p in PLAN_DIST:
        col[f'sd_{p}'] = sd[p]
    X = np.stack([np.asarray(col[f], np.float32)[cand] for f in FEATS], axis=1)
    lab = np.zeros(cand.sum(), np.uint8)                 # bit 0 enh, bit 1 enh_nec, bit 2 full
    for bit, k in enumerate(RECDEF):
        lab |= (targets[k][cand].astype(np.uint8) << bit)

    # fixed training sample (patient-specific seed): positives, near negatives, far negatives
    rr = np.random.default_rng(SEED + DEV.index(s))
    y = (lab & 1).astype(bool); dc = d_tum[cand]
    strata = [np.flatnonzero(y), np.flatnonzero(~y & (dc <= NEAR_MM)), np.flatnonzero(~y & (dc > NEAR_MM))]
    take, wts = [], []
    for idx, n in zip(strata, [N_POS, N_NEAR, N_FAR]):
        if idx.size == 0:
            continue
        pick = rr.choice(idx, size=min(n, idx.size), replace=False)
        take.append(pick); wts.append(np.full(pick.size, idx.size / pick.size))     # inverse sampling weight
    take = np.concatenate(take); wts = np.concatenate(wts)
    wts = wts * (50_000.0 / wts.sum())                   # every patient carries the same total weight
    np.save(FEAT_DIR / f'{s}_X.npy', X)
    np.savez(FEAT_DIR / f'{s}_meta.npz', lab=lab, take=take, w=wts.astype(np.float32), version=FEAT_VERSION,
             base=json.dumps({k: (v.item() if hasattr(v, 'item') else v) for k, v in base.items()}))
    return base

t0 = time.time()
base_rows = []
for i, s in enumerate(DEV, 1):
    mf = FEAT_DIR / f'{s}_meta.npz'
    if mf.exists() and (FEAT_DIR / f'{s}_X.npy').exists() and str(np.load(mf)['version']) == FEAT_VERSION:
        base_rows.append(json.loads(str(np.load(mf)['base'])))          # cached from an earlier run
    else:
        base_rows.append(build_subject(s))
    if i % 20 == 0:
        log(f'  features {i}/{len(DEV)}  {(time.time()-t0)/60:.1f} min')
BASE = pd.DataFrame(base_rows).set_index('subject')
BASE.to_csv(OUTF / 'baselines_dev.csv')

# Cross-check: baselines must equal the earlier feasibility run (same data, same rule)
fz_runs = [p for p in sorted((ROOT / 'Results' / 'step5_fusion').glob('feasibility_*/feasibility_per_subject.csv'))]
if fz_runs:
    fz0 = pd.read_csv(fz_runs[-1]).set_index('subject').loc[DEV]
    chk = {'unet_same_rule|1.0|enh': 'cov_unet_same_rule', 'rank_fusion|1.0|enh': 'cov_fuse_rank_4',
           'dataset_unet|1.0|enh': 'covds_unet', 'dataset_standard|1.0|enh': 'covds_standard'}
    for a, c in chk.items():
        dmax = float(np.nanmax(np.abs(BASE.loc[DEV, a].values - fz0[c].values)))
        log(f'  cross-check {a} vs feasibility {c}: max |diff| = {dmax:.2e}')
        assert dmax < 1e-9, f'Baseline {a} differs from the feasibility run — stop and report.'
else:
    log('  (no feasibility run found for the cross-check)')
assert set(BASE.index) == set(DEV), 'baseline table does not match the dev set'
log(f'Features ready ({len(FEATS)} columns) in {(time.time()-t0)/60:.1f} min')
log(f'Candidate radius widened for {(BASE.cand_radius_mm > R_CAND).sum()} subjects; '
    f'median enhancing-recurrence ceiling inside candidates {100*BASE.cand_ceiling_enh.median():.2f}%')

# ---------------- B. training / out-of-fold scoring ----------------
def train_set(subjects, cols):
    ci = [FI[c] for c in cols]
    Xs, ys, ws = [], [], []
    for s in subjects:
        m = np.load(FEAT_DIR / f'{s}_meta.npz')
        X = np.load(FEAT_DIR / f'{s}_X.npy', mmap_mode='r')
        Xs.append(np.asarray(X[m['take']][:, ci])); ys.append((m['lab'][m['take']] & 1).astype(np.int8)); ws.append(m['w'])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)

def score_subject(model, s, cols):
    ci = [FI[c] for c in cols]
    X = np.load(FEAT_DIR / f'{s}_X.npy', mmap_mode='r')
    lab = np.load(FEAT_DIR / f'{s}_meta.npz')['lab']
    p = model.predict_proba(np.asarray(X[:, ci]))[:, 1]
    row = {'subject': s}
    V = int(BASE.loc[s, 'V'])
    for fr in FRACS:
        sel, tie = top_sel(p, max(1, int(round(fr * V))))
        for bit, k in enumerate(RECDEF):
            n = BASE.loc[s, f'n_{k}']
            row[f'{fr}|{k}'] = (((lab >> bit) & 1).astype(bool) & sel).sum() / n if n else np.nan
        if fr == 1.0:
            row['tie'] = tie
    return row

dev_tab = split.set_index('subject').loc[DEV]
strata_cv = (dev_tab['cohort'] + '_' + dev_tab['failure'].astype(str)).values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
FOLDS = [(np.array(DEV)[tr], np.array(DEV)[te]) for tr, te in skf.split(DEV, strata_cv)]
JOBS = [(v, f'cv{k}', tr, te) for v in VARIANTS for k, (tr, te) in enumerate(FOLDS)]
for c in ['TUM', 'LUMIERE', 'RHUH']:          # leave-one-centre-out, full model only
    te = np.array([s for s in DEV if cohort_of[s] == c]); tr = np.array([s for s in DEV if cohort_of[s] != c])
    JOBS.append(('full', f'loco_{c}', tr, te))

imp_rows = []
t0 = time.time()
for j, (v, tag, tr, te) in enumerate(JOBS, 1):
    part = OUTF / 'parts' / f'{v}__{tag}.csv'
    if part.exists():
        continue
    cols = VARIANTS[v]
    Xtr, ytr, wtr = train_set(tr, cols)
    model = make_model()
    model.fit(Xtr, ytr, sample_weight=wtr)
    del Xtr, ytr, wtr; gc.collect()
    rows = [score_subject(model, s, cols) for s in te]
    out = pd.DataFrame(rows); out['variant'] = v; out['fold'] = tag
    out.to_csv(part, index=False)
    if v == 'full' and tag.startswith('cv') and hasattr(model, 'booster_'):
        g = model.booster_.feature_importance(importance_type='gain')
        imp_rows += [{'fold': tag, 'feature': f, 'gain': float(x)} for f, x in zip(cols, g)]
        pd.DataFrame(imp_rows).to_csv(OUTF / 'feature_importance_full.csv', index=False)
    log(f'  [{j}/{len(JOBS)}] {v} {tag}: trained on {len(tr)}, scored {len(te)}  ({(time.time()-t0)/60:.1f} min)')

# ---------------- C. results ----------------
R = pd.concat([pd.read_csv(p) for p in sorted((OUTF / 'parts').glob('*.csv'))], ignore_index=True)
R.to_csv(OUTF / 'oof_learned_all.csv', index=False)
cv_ = R[R.fold.str.startswith('cv')]
assert cv_.groupby('variant').subject.nunique().eq(len(DEV)).all(), 'some variant does not cover every dev subject'

tab = BASE.copy()
tab['cohort'] = [cohort_of[s] for s in tab.index]; tab['failure'] = [bool(fail_of[s]) for s in tab.index]
add = {}
for v in VARIANTS:
    q = cv_[cv_.variant == v].set_index('subject')
    for c in q.columns:
        if '|' in c:
            add[f'learned_{v}|{c}'] = q[c]
lo = R[R.fold.str.startswith('loco')].set_index('subject')
for c in lo.columns:
    if '|' in c:
        add[f'learned_loco|{c}'] = lo[c]
tab = pd.concat([tab, pd.DataFrame(add).reindex(tab.index)], axis=1)
tab.to_csv(OUTF / 'per_subject_all.csv')

def boot(dd, n=4000, seed=0):
    rr = np.random.default_rng(seed); idx = rr.integers(0, dd.size, (n, dd.size)); m = dd[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def compare(a, ref, mask, grp):
    q = tab[mask][[a, ref]].dropna()
    dd = 100 * (q[a] - q[ref]).values
    p = wilcoxon(q[a], q[ref]).pvalue if np.any(dd != 0) else 1.0
    lo_, hi_ = boot(dd)
    return {'plan': a, 'reference': ref, 'group': grp, 'n': len(q), 'mean_%': 100 * q[a].mean(),
            'ref_%': 100 * q[ref].mean(), 'diff_pp': dd.mean(), 'ci_low': lo_, 'ci_high': hi_,
            'pct_better': 100 * (dd > 0).mean(), 'pct_worse': 100 * (dd < 0).mean(), 'p': p}

REFS = ['dataset_unet', 'rank_fusion', 'unet_same_rule', 'dataset_standard']
groups = [('all', np.ones(len(tab), bool)), ('failure', tab.failure.values)] + \
         [(c, (tab.cohort == c).values) for c in ['TUM', 'LUMIERE', 'RHUH']]
out = []
for k in RECDEF:
    plans_k = [f'learned_{v}|1.0|{k}' for v in VARIANTS] + [f'learned_loco|1.0|{k}', f'rank_fusion|1.0|{k}']
    for a in plans_k:
        for ref in REFS:
            rc = f'{ref}|1.0|{k}'
            if rc == a or rc not in tab:
                continue
            for grp, m in groups:
                out.append({**compare(a, rc, m, grp), 'target': k})
CMP = pd.DataFrame(out); CMP.to_csv(OUTF / 'compare_all.csv', index=False)

# ablations vs the full model (paired, enhancing target)
abl = [compare(f'learned_{v}|1.0|enh', 'learned_full|1.0|enh', m, g) for v in VARIANTS if v != 'full'
       for g, m in groups[:2]]
ABL = pd.DataFrame(abl); ABL.to_csv(OUTF / 'ablations_vs_full.csv', index=False)

# volume curve (enhancing target), mean coverage per volume fraction
vc = []
for fr in FRACS:
    for name in ['learned_full', 'rank_fusion', 'unet_same_rule']:
        c = f'{name}|{fr}|enh'
        vc.append({'plan': name, 'frac_V': fr, 'mean_%': 100 * tab[c].mean(),
                   'failure_mean_%': 100 * tab.loc[tab.failure, c].mean()})
VC = pd.DataFrame(vc); VC.to_csv(OUTF / 'volume_curve.csv', index=False)

pd.set_option('display.width', 250)
show = ['plan', 'reference', 'group', 'n', 'mean_%', 'ref_%', 'diff_pp', 'ci_low', 'ci_high', 'pct_better', 'p']
print('\n=== PRIMARY: learned full model vs references (enhancing, iso-volumetric, dev OOF) ===')
print(CMP[(CMP.plan == 'learned_full|1.0|enh') & CMP.group.isin(['all', 'failure'])][show].round(3).to_string(index=False))
print('\n=== Secondary targets (learned full) ===')
print(CMP[CMP.plan.isin(['learned_full|1.0|enh_nec', 'learned_full|1.0|full']) & (CMP.group == 'all')][show].round(3).to_string(index=False))
print('\n=== Per cohort (learned full vs dataset U-Net, enhancing) ===')
print(CMP[(CMP.plan == 'learned_full|1.0|enh') & (CMP.reference == 'dataset_unet|1.0|enh')
          & CMP.group.isin(['TUM', 'LUMIERE', 'RHUH'])][show].round(3).to_string(index=False))
print('\n=== Leave-one-centre-out (enhancing) ===')
print(CMP[(CMP.plan == 'learned_loco|1.0|enh') & CMP.group.isin(['all', 'failure', 'TUM', 'LUMIERE', 'RHUH'])
          & CMP.reference.isin(['dataset_unet|1.0|enh', 'rank_fusion|1.0|enh'])][show].round(3).to_string(index=False))
print('\n=== Ablations vs full model (enhancing; negative diff = the removed part helped) ===')
print(ABL[show].round(3).to_string(index=False))
print('\n=== Volume curve (enhancing coverage %, dev) ===')
print(VC.pivot(index='frac_V', columns='plan', values='mean_%').round(2).to_string())
if imp_rows:
    print('\n=== Feature importance (gain share, mean over 5 folds) ===')
    fi = pd.DataFrame(imp_rows).groupby('feature').gain.mean(); print((100 * fi / fi.sum()).sort_values(ascending=False).round(2).to_string())

# pre-registered decision rule
def row(a, ref, g='all'):
    return CMP[(CMP.plan == a) & (CMP.reference == ref) & (CMP.group == g)].iloc[0]
vr = row('learned_full|1.0|enh', 'rank_fusion|1.0|enh'); vu = row('learned_full|1.0|enh', 'dataset_unet|1.0|enh')
if vr.diff_pp < 0.3 or vr.ci_low <= 0:
    decision = 'KEEP SIMPLE RANK FUSION: learned fusion does not beat rank fusion by >=0.3 pp with a CI above 0.'
elif vu.ci_low > 0:
    decision = 'FREEZE LEARNED FUSION: beats rank fusion and dataset U-Net (CI above 0). Next: single locked test run.'
else:
    decision = 'LEARNED > RANK FUSION, but not clearly > dataset U-Net (CI includes 0). Discuss before the test run.'
print('\nDECISION:', decision)
log(f'Decision: {decision}')

meta = {'script': 'step5_learned_fusion_v1.py', 'out': str(OUTF), 'backend': BACKEND, 'hyperparameters': HP,
        'features': FEATS, 'variants': VARIANTS, 'cand_radius_mm': R_CAND, 'samples_per_patient': [N_POS, N_NEAR, N_FAR],
        'near_mm': NEAR_MM, 'fractions': FRACS, 'cv': '5-fold StratifiedKFold seed 2026 on cohort x failure',
        'n_dev': len(DEV), 'test_set_evaluated': False, 'decision': decision}
(OUTF / 'run_meta.json').write_text(json.dumps(meta, indent=2))
(OUTF / 'run_log.txt').write_text('\n'.join(LOG))
print('\nSaved:', [p.name for p in sorted(OUTF.iterdir())])
