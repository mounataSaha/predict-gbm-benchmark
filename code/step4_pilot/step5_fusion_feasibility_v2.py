# step5_fusion_feasibility_v2.py
# v2: skips prediction files that are not on the patient grid (e.g. stored as 129^3) and reports them.
# Feasibility check for multi-model fusion, DEVELOPMENT set only (test set untouched). No training, no tuning:
#   A. extract the other models' predictions from the archive (once)
#   B. check whether the dataset unet_plan = top-k of 0.2*U-Net + 0.8*distance prior (PREDICT-GBM paper, Methods)
#   C. iso-volumetric coverage of single models, two fixed-rule fusions, and a per-patient oracle (upper bound)
# Run with exec() in the same Colab session after step4_pilot_partB_v3.py (uses DATA, DEV, load, sigmoid, topv,
# tumour_index, cohort_of, fail_of, tar_path, ROOT, log).
import tarfile, re, shutil, time
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, center_of_mass
from scipy.stats import rankdata, wilcoxon

STAMP5 = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT5 = ROOT / 'Results' / 'step5_fusion' / f'feasibility_{STAMP5}'
OUT5.mkdir(parents=True, exist_ok=True)
print('Outputs ->', OUT5.relative_to(ROOT))

# ---------------- A. extract predictions ----------------
PRED_FILES = ['sbtc_pred.nii.gz', 'gliodil_pred.nii.gz', 'pinngbm_pred.nii.gz', 'lmi_pred.nii.gz', 'gliomap_pred.nii.gz']
SAFE5 = re.compile(r'^[A-Za-z0-9_\-\.]+$')
have = sum(1 for _ in DATA.rglob('*_pred.nii.gz'))
if have >= 243 * 4 + 242 + 112:          # unet + sbtc + gliodil + pinngbm (243 each) + lmi 242 + gliomap 112
    print('Prediction files already extracted:', have)
else:
    t0, n = time.time(), 0
    with tarfile.open(tar_path, mode='r|gz') as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = Path(m.name).parts
            base, subj = parts[-1], (parts[-2] if len(parts) >= 2 else '')
            if base in PRED_FILES and SAFE5.match(subj) and SAFE5.match(base) and subj not in ('.', '..'):
                dest = DATA / subj / base
                if not dest.exists():
                    with tf.extractfile(m) as src, open(dest, 'wb') as dst:
                        shutil.copyfileobj(src, dst)
                    n += 1
    print(f'Extracted {n} prediction files in {(time.time()-t0)/60:.1f} min')
print('Prediction files now:', sum(1 for _ in DATA.rglob('*_pred.nii.gz')))

# ---------------- helpers ----------------
def pct_rank(x):
    # per-patient percentile rank in (0,1]; ties share the average rank
    return rankdata(x, method='average') / x.size

def com_closeness(core_mask, shape, b, brain_f):
    # 1 - distance to the tumour-core centre of mass, normalised by the largest distance inside the brain
    c = np.array(center_of_mass(core_mask))
    grid = np.unravel_index(b, shape)
    d = np.sqrt(sum((g - ci) ** 2 for g, ci in zip(grid, c)))
    return 1.0 - d / d.max()

def plan_from(score, V):
    idx, tie = topv(score, V)
    sel = np.zeros(score.size, bool); sel[idx] = True
    return sel, tie

def cov(sel, t):
    n = int(t.sum())
    return (t & sel).sum() / n if n else np.nan

# ---------------- B + C ----------------
rows5, dice_rows, pred_stats = [], [], []
shape_skip = {}          # model -> list of (subject, shape) for predictions not on the patient grid
t0 = time.time()
for i, s in enumerate(DEV, 1):
    d = DATA / s
    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    brain_f = binary_fill_holes(brain)
    b = np.flatnonzero(brain_f)
    in_brain = brain.ravel()[b]
    rec = load(d / 'recurrence_preop.nii.gz').ravel()[b]
    enh = (rec == 3) & in_brain
    seg = np.rint(load(d / 'tumor_seg.nii.gz'))
    core = np.isin(seg, [1, 3])
    if not core.any():                       # no necrotic/enhancing core: fall back to the whole tumour
        core = np.isin(seg, [1, 2, 3])
    assert core.any(), f'{s}: empty tumour'
    std_full = load(d / 'standard_plan.nii.gz') > 0
    V = int(std_full.sum())
    logit = load(d / 'unet_pred.nii.gz').astype(np.float64)
    U = sigmoid(logit.ravel()[b])
    U_s = sigmoid(gaussian_filter(logit, 1.0).ravel()[b])                 # smoothed logits
    U_s2 = gaussian_filter(sigmoid(logit), 1.0).ravel()[b]                # smoothed probabilities
    close_com = com_closeness(core, brain.shape, b, brain_f)
    close_core = -distance_transform_edt(~core).ravel()[b]

    scores = {'unet_same_rule': U}
    for name in ['sbtc', 'gliodil', 'pinngbm', 'lmi', 'gliomap']:
        f = d / f'{name}_pred.nii.gz'
        if f.exists():
            arr = load(f)
            if arr.shape != brain.shape:
                shape_skip.setdefault(name, []).append((s, tuple(arr.shape)))
                continue
            p = arr.astype(np.float64).ravel()[b]
            scores[name] = p
            pred_stats.append({'subject': s, 'model': name, 'min': p.min(), 'max': p.max(),
                               'frac_zero': float((p == 0).mean()), 'n_unique': int(np.unique(p[:200000]).size)})

    # B. candidate rules for the dataset unet_plan (Dice vs dataset file)
    up = (load(d / 'unet_plan.nii.gz') > 0).ravel()[b]
    if i <= 30:
        for cname, sc in {'U': U, '0.2U+0.8com': 0.2 * U + 0.8 * close_com,
                          '0.2Us+0.8com': 0.2 * U_s + 0.8 * close_com, '0.2Us2+0.8com': 0.2 * U_s2 + 0.8 * close_com}.items():
            sel, _ = plan_from(sc, int(up.sum()))
            dice_rows.append({'subject': s, 'rule': cname, 'dice': 2 * (sel & up).sum() / (sel.sum() + up.sum())})

    # C. plans from single scores and fixed-rule fusions (all iso-volumetric, same rule)
    scores['unet_plus_com'] = 0.2 * U_s2 + 0.8 * close_com                   # PREDICT-GBM style post-processing
    base_models = [m for m in ['unet_same_rule', 'sbtc', 'gliodil', 'pinngbm'] if m in scores]
    ranks = {m: pct_rank(scores[m]) for m in base_models}
    scores['fuse_rank_4'] = np.mean([ranks[m] for m in base_models], axis=0)          # U-Net + 3 growth models
    scores['fuse_rank_4_close'] = 0.5 * scores['fuse_rank_4'] + 0.5 * pct_rank(close_core)
    scores['fuse_rank_unet_growth'] = 0.5 * ranks['unet_same_rule'] + 0.5 * np.mean(
        [ranks[m] for m in base_models if m != 'unet_same_rule'], axis=0)

    r = {'subject': s, 'cohort': cohort_of[s], 'failure': fail_of[s], 'V': V, 'n_enh': int(enh.sum())}
    for name, sc in scores.items():
        sel, tie = plan_from(sc, V)
        r[f'cov_{name}'] = cov(sel, enh); r[f'tie_{name}'] = tie
    for name in ['standard', 'unet', 'sbtc', 'gliodil', 'pinngbm', 'lmi', 'gliomap']:
        f = d / f'{name}_plan.nii.gz'
        if f.exists():
            r[f'covds_{name}'] = cov((load(f) > 0).ravel()[b], enh)
    rows5.append(r)
    if i % 20 == 0:
        print(f'  {i}/{len(DEV)} subjects, {(time.time()-t0)/60:.1f} min')

fz = pd.DataFrame(rows5); fz.to_csv(OUT5 / 'feasibility_per_subject.csv', index=False)
dz = pd.DataFrame(dice_rows); dz.to_csv(OUT5 / 'unet_plan_rule_dice.csv', index=False)
ps = pd.DataFrame(pred_stats); ps.to_csv(OUT5 / 'prediction_value_stats.csv', index=False)
print('\n=== Prediction files NOT on the patient grid (skipped) ===')
if shape_skip:
    for k, v in shape_skip.items():
        shapes = sorted({sh for _, sh in v})
        print(f'  {k}: {len(v)} dev subjects skipped, shapes {shapes}')
    pd.DataFrame([{'model': k, 'subject': s_, 'shape': str(sh)} for k, v in shape_skip.items() for s_, sh in v]
                 ).to_csv(OUT5 / 'predictions_skipped_shape.csv', index=False)
else:
    print('  none')
print('Models available per dev subject:', {m: int(fz[f'cov_{m}'].notna().sum()) for m in
      ['sbtc', 'gliodil', 'pinngbm', 'lmi', 'gliomap'] if f'cov_{m}' in fz})

pd.set_option('display.width', 250)
print('\n=== B. Which rule reproduces the dataset unet_plan? (first 30 dev subjects, Dice) ===')
print(dz.groupby('rule')['dice'].describe()[['mean', 'min', '50%', 'max']].round(4).to_string())

print('\n=== Prediction value ranges (median over subjects) ===')
print(ps.groupby('model')[['min', 'max', 'frac_zero', 'n_unique']].median().round(4).to_string())

def boot(dd, n=4000, seed=0):
    rr = np.random.default_rng(seed); idx = rr.integers(0, dd.size, (n, dd.size)); m = dd[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def compare(col, ref, grp_mask, grp):
    q = fz[grp_mask][[col, ref]].dropna()
    dd = 100 * (q[col] - q[ref]).values
    p = wilcoxon(q[col], q[ref]).pvalue if np.any(dd != 0) else 1.0
    lo, hi = boot(dd)
    return {'plan': col.replace('cov_', ''), 'group': grp, 'n': len(q), 'mean_%': 100 * q[col].mean(),
            'diff_vs_ref_pp': dd.mean(), 'ci_low': lo, 'ci_high': hi, 'pct_better': 100 * (dd > 0).mean(),
            'pct_worse': 100 * (dd < 0).mean(), 'p': p}

cand = [c for c in fz.columns if c.startswith('cov_')] + [c for c in fz.columns if c.startswith('covds_')]
for ref in ['cov_unet_same_rule', 'covds_unet']:
    out = []
    for c in cand:
        if c == ref:
            continue
        for grp, mask in [('all', np.ones(len(fz), bool)), ('failure', fz['failure'].values)]:
            out.append(compare(c, ref, mask, grp))
    t = pd.DataFrame(out)
    t.to_csv(OUT5 / f'compare_vs_{ref}.csv', index=False)
    print(f'\n=== C. Enhancing coverage vs {ref} (dev) ===')
    print(t.round(3).to_string(index=False))

# Oracle: best plan per patient among single models (upper bound for model selection)
single = ['cov_unet_same_rule', 'cov_sbtc', 'cov_gliodil', 'cov_pinngbm', 'cov_lmi', 'covds_lmi', 'covds_standard']
avail = [c for c in single if c in fz]
fz['oracle_best_single'] = fz[avail].max(axis=1)
print('\n=== Upper bound: per-patient best single model (oracle, not achievable) ===')
for grp, g in [('all', fz), ('failure', fz[fz.failure])]:
    print(f'  [{grp}] oracle {100*g.oracle_best_single.mean():.2f}% vs U-Net same rule {100*g.cov_unet_same_rule.mean():.2f}% '
          f'(+{100*(g.oracle_best_single - g.cov_unet_same_rule).mean():.2f} pp)')
print('  Which model is best per patient (ties counted for each):')
best = fz[avail].eq(fz[avail].max(axis=1), axis=0).sum().rename(lambda x: x.replace('cov_', '').replace('covds_', 'dataset_'))
print('  ', best.to_dict())
print('\n  Correlation of per-patient coverage between models (lower = more complementary):')
print(fz[avail].corr().round(2).to_string())
log(f'Fusion feasibility done -> {OUT5.relative_to(ROOT)}')
print('\nSaved:', [p.name for p in sorted(OUT5.iterdir())])
