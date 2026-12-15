# step4_pilot_partB_v3.py
# Step 4 pilot, Cells 7-12 of 03_step4_full_run.ipynb (version 3, 2026-11-30).
# Run with exec() in the same Colab session after Cells 1-6 have run.
# v3 fixes: tumor_seg labels are stored as floats (e.g. 1.0000000196); v2 compared them exactly and lost the
# tumour mask for 89 of 95 TUM dev subjects, so their tract prior was zero. Labels are now rounded (np.rint),
# as PredictGBM's load_segmentation does. Adds a shuffled-weights negative control (another subject's tract
# weights), because the mirrored control is weak for a near-symmetric atlas.
# v2 design kept: sigmoid(logit) U-Net score; one plan rule for every plan; primary reference = same-rule U-Net.

# Write v3 outputs to a NEW folder so the v2 outputs (kept for the record) are not overwritten
STAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT = ROOT / 'Results' / 'pilot' / f'pilot_v3_{STAMP}'
OUT.mkdir(parents=True, exist_ok=True)
LOG = []
log(f'v3 run {STAMP} | outputs -> {OUT.relative_to(ROOT)}')


# Cell 7 — Sanity checks (the notebook stops if any fails)
# Decision 2026-11-30 (diagnostic Cell 7b): unet_pred holds logits (about -9 to +14), and the dataset unet_plan
# cannot be reproduced from the released unet_pred by any PredictGBM rule (best mean Dice 0.88).
# Therefore every plan in this study, including the U-Net baseline, is built here with ONE rule:
#   score -> top-V voxels inside the hole-filled brain mask, V = voxel count of the dataset standard plan.
# U-Net score = sigmoid(logit). The dataset unet_plan is kept only as a published reference.
from scipy.ndimage import binary_fill_holes
rng = np.random.default_rng(0)
check_subj = list(rng.choice(sorted(cov['subject'].unique()), size=20, replace=False))

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))

def topv(score, V):
    idx = np.argpartition(-score, V - 1)[:V]
    thr = score[idx].min()
    tie = int((score == thr).sum()) > int((score[idx] == thr).sum())
    return idx, tie

rows = []
for s in check_subj:
    d = DATA / s
    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    cand = np.flatnonzero(binary_fill_holes(brain))
    logit = load(d / 'unet_pred.nii.gz').ravel()[cand]
    u = sigmoid(logit)
    wm = load(d / 'wm_pbmap.nii.gz').astype(np.float32).ravel()[cand]
    std_full = load(d / 'standard_plan.nii.gz') > 0
    V = int(std_full.sum())
    std_in_cand = int(std_full.ravel()[cand].sum())
    tum_vox = int(np.isin(np.rint(load(d / 'tumor_seg.nii.gz')), [1, 2, 3]).sum())   # labels are stored as floats: round first
    idx, tie = topv(u, V)
    frac_tract = (tract_max > 0.2).ravel()[np.flatnonzero(brain)].sum() / (tract_max > 0.2).sum()
    rows.append({'subject': s, 'logit_min': float(logit.min()), 'logit_max': float(logit.max()),
                 'sig_min': float(u.min()), 'sig_max': float(u.max()), 'wm_min': float(wm.min()), 'wm_max': float(wm.max()),
                 'V_standard_file': V, 'standard_inside_filled_mask': std_in_cand, 'n_candidates': int(cand.size),
                 'tie_at_threshold': tie, 'tract_mass_inside_brain': frac_tract, 'tumour_vox': tum_vox})
sc = pd.DataFrame(rows)
sc.to_csv(OUT / 'sanity_checks.csv', index=False)
print(sc.round(4).to_string(index=False))

ok_finite = np.isfinite(sc[['logit_min', 'logit_max']].values).all()
ok_sig = sc['sig_min'].min() >= 0 and sc['sig_max'].max() <= 1 and sc['sig_max'].min() < 1   # not saturated
ok_wm = sc['wm_min'].min() >= -1e-6 and sc['wm_max'].max() <= 1 + 1e-6
ok_std = bool((sc['standard_inside_filled_mask'] == sc['V_standard_file']).all())
ok_align = sc['tract_mass_inside_brain'].median()
log(f'\nunet_pred treated as logits; sigmoid finite and not saturated: {ok_finite and ok_sig}')
log(f'wm_pbmap within [0,1]: {ok_wm}')
log(f'Standard plan lies fully inside the hole-filled brain mask (so iso-volume is exact): {ok_std}')
log(f'Share of tract mass (p>0.2) inside patient brain mask, median: {ok_align:.3f}')
log(f'Subjects with ties at the selection threshold: {int(sc["tie_at_threshold"].sum())} / {len(sc)}')
assert ok_finite and ok_sig, 'U-Net scores invalid after sigmoid — stop and report.'
assert ok_wm, 'wm_pbmap is not 0-1 — stop and report.'
assert ok_std, 'Standard plan extends outside the candidate mask — stop and report.'
assert ok_align > 0.90, 'Tracts do not sit inside the patient brain — grid misalignment. Stop and report.'
log(f'Pre-op tumour voxels (after rounding labels), min over checked subjects: {sc["tumour_vox"].min()}')
assert (sc['tumour_vox'] > 0).all(), 'Empty pre-op tumour mask — stop and report.'
log('ALL SANITY CHECKS PASSED')


# Cell 8 — Lock the development / test split (created once, then only re-read)
std_cov = cov[cov['plan'] == 'standard_plan'].set_index('subject')
base = pd.DataFrame({'subject': std_cov.index, 'cohort': std_cov['cohort'].values,
                     'failure': (std_cov['cov_enh'] < 0.5).values})

if SPLIT_CSV.is_file():
    split = pd.read_csv(SPLIT_CSV)
    log(f'Existing locked split re-used: {SPLIT_CSV.relative_to(ROOT)}')
else:
    from sklearn.model_selection import train_test_split
    strata = base['cohort'] + '_' + base['failure'].astype(str)
    dev_s, test_s = train_test_split(base['subject'], test_size=0.30, random_state=2026, stratify=strata)
    split = base.copy()
    split['split'] = np.where(split['subject'].isin(test_s), 'test', 'dev')
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_CSV, index=False)
    h = hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest()
    (SPLIT_DIR / 'dev_test_split_v1.sha256.txt').write_text(h + '\n')
    log(f'NEW split created and locked: {SPLIT_CSV.relative_to(ROOT)} sha256={h}')

assert len(split) == 235 and set(split['subject']) == set(base['subject'])
log(split.groupby(['split', 'cohort']).size().unstack(fill_value=0).to_string())
log(split.groupby('split')['failure'].agg(['sum', 'count']).rename(columns={'sum': 'failures', 'count': 'n'}).to_string())
DEV = sorted(split.loc[split['split'] == 'dev', 'subject'])
log(f'Development subjects used in this notebook: {len(DEV)} (test set untouched)')


# Cell 9 — Run all priors and alphas on the development set
ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0]
RECDEF = [('enh', [3]), ('enh_nec', [1, 3]), ('full', [1, 2, 3])]

def tract_weights(SUP, P, tumour_flat_idx):
    # w_k = mean probability of tract k inside the pre-op tumour (pre-op information only)
    pos_t = np.clip(np.searchsorted(SUP, tumour_flat_idx), 0, SUP.size - 1)
    hit_t = SUP[pos_t] == tumour_flat_idx
    return P[:, pos_t[hit_t]].astype(np.float32).sum(axis=1) / max(tumour_flat_idx.size, 1)   # (64,)

def tumour_index(d):
    # tumor_seg labels are stored as floats (e.g. 1.0000000196): round first, as PredictGBM does
    return np.flatnonzero(np.isin(np.rint(load(d / 'tumor_seg.nii.gz')), [1, 2, 3]).ravel())

def prior_from_tracts(SUP, P, b, tumour_flat_idx, w=None):
    # Tumour-seeded tract prior evaluated at brain voxels b: T = max_k w_k * P_k
    if w is None:
        w = tract_weights(SUP, P, tumour_flat_idx)
    pos_b = np.clip(np.searchsorted(SUP, b), 0, SUP.size - 1)
    hit_b = SUP[pos_b] == b
    T = np.zeros(b.size, np.float32)
    rows_b = pos_b[hit_b]
    acc = np.zeros(rows_b.size, np.float32)
    for k in range(P.shape[0]):
        if w[k] > 0:
            np.maximum(acc, w[k] * P[k, rows_b].astype(np.float32), out=acc)
    T[hit_b] = acc
    return T, w

cohort_of = dict(zip(split['subject'], split['cohort']))
fail_of = dict(zip(split['subject'], split['failure']))

# Shuffled-weights negative control: each subject gets the tract weights of ANOTHER dev subject
# (fixed permutation without fixed points). Same prior shape and strength, wrong tracts.
W_OWN = {s: tract_weights(SUP_T, P_T, tumour_index(DATA / s)) for s in DEV}
n_empty = sum(1 for s in DEV if W_OWN[s].sum() == 0)
log(f'Dev subjects whose tumour touches no tract: {n_empty}')
perm_rng = np.random.default_rng(2026)
while True:
    perm = perm_rng.permutation(len(DEV))
    if not np.any(perm == np.arange(len(DEV))):
        break
DONOR = {DEV[i]: DEV[perm[i]] for i in range(len(DEV))}

long_rows, weight_rows = [], []
t0 = time.time()
for i, s in enumerate(DEV, 1):
    d = DATA / s
    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    b = np.flatnonzero(binary_fill_holes(brain))          # candidate voxels for every plan
    in_brain = brain.ravel()[b]                           # coverage rule of 21_baseline.py (unfilled mask)
    rec = load(d / 'recurrence_preop.nii.gz').ravel()[b]
    tumour = tumour_index(d)
    assert tumour.size > 0, f'{s}: empty tumour mask'
    u = sigmoid(load(d / 'unet_pred.nii.gz').ravel()[b])
    wm = load(d / 'wm_pbmap.nii.gz').astype(np.float64).ravel()[b]
    std_full = load(d / 'standard_plan.nii.gz') > 0
    std = std_full.ravel()[b]
    up = (load(d / 'unet_plan.nii.gz') > 0).ravel()[b]
    V = int(std_full.sum())
    targets = {k: np.isin(rec, labs) & in_brain for k, labs in RECDEF}

    T_tract, w_t = prior_from_tracts(SUP_T, P_T, b, tumour, W_OWN[s])
    T_mirr, w_m = prior_from_tracts(SUP_M, P_M, b, tumour)
    T_shuf, _ = prior_from_tracts(SUP_T, P_T, b, tumour, W_OWN[DONOR[s]])
    weight_rows.append({'subject': s, **{n: float(x) for n, x in zip(TRACT_NAMES, w_t)}})
    priors = {'tract': T_tract, 'shuffled_tract_control': T_shuf, 'wm_control': wm, 'mirrored_tract_control': T_mirr}

    def score_row(sel, prior, alpha, tie=False):
        r = {'subject': s, 'cohort': cohort_of[s], 'failure': fail_of[s], 'prior': prior, 'alpha': alpha,
             'V': V, 'n_sel': int(sel.sum()), 'tie': tie, 'tumour_vox': int(tumour.size)}
        for k, t in targets.items():
            n = int(t.sum()); r[f'n_{k}'] = n
            r[f'cov_{k}'] = (t & sel).sum() / n if n else np.nan
        return r

    long_rows.append(score_row(std, 'standard_plan', np.nan))
    long_rows.append(score_row(up, 'unet_plan_dataset', np.nan))   # published reference only
    for pname, pr in priors.items():
        for a in ALPHAS:
            if a == 0.0 and pname != 'tract':
                continue                      # alpha=0 is identical for every prior
            idx, tie = topv(u + a * pr, V)
            sel = np.zeros(b.size, bool); sel[idx] = True
            assert sel.sum() == V
            long_rows.append(score_row(sel, 'unet_only' if a == 0.0 else pname, a, tie))
    if i % 20 == 0:
        print(f'  {i}/{len(DEV)} subjects, {(time.time()-t0)/60:.1f} min')

res = pd.DataFrame(long_rows)
res.to_csv(OUT / 'pilot_dev_per_subject.csv', index=False)
pd.DataFrame(weight_rows).to_csv(OUT / 'tract_weights_dev.csv', index=False)
log(f'Done: {len(DEV)} subjects, {len(res)} rows in {(time.time()-t0)/60:.1f} min')
own = ~res.prior.isin(['standard_plan', 'unet_plan_dataset'])
log(f'Iso-volume held for every plan built here: {bool((res.loc[own, "n_sel"] == res.loc[own, "V"]).all())}')
log(f'Plans with a tie at the threshold: {int(res["tie"].sum())}')


# Cell 10 — Descriptive alpha curve on the development set (no selection, for the figure)
curve = (res.groupby(['prior', 'alpha'], dropna=False)[['cov_enh', 'cov_enh_nec', 'cov_full']]
            .mean().mul(100).round(2).reset_index())
curve.to_csv(OUT / 'alpha_curve_dev.csv', index=False)
print(curve.to_string(index=False))

import matplotlib
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 4.5))
for pname, style in [('tract', 'o-'), ('shuffled_tract_control', 'd-.'), ('wm_control', 's--'), ('mirrored_tract_control', '^:')]:
    q = curve[curve['prior'].isin([pname, 'unet_only'])].sort_values('alpha')
    ax.plot(q['alpha'], q['cov_enh'], style, label=pname)
for ref, col in [('unet_only', 'black'), ('unet_plan_dataset', 'tab:gray'), ('standard_plan', 'crimson')]:
    lab = 'U-Net, same rule (alpha=0)' if ref == 'unet_only' else ref
    ax.axhline(curve.loc[curve['prior'] == ref, 'cov_enh'].iloc[0], color=col, ls='--', lw=1, label=lab)
ax.set_xlabel('alpha'); ax.set_ylabel('mean enhancing coverage (%)')
ax.set_title(f'Development set (n={len(DEV)}), iso-volumetric')
ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout()
plt.savefig(OUT / 'alpha_curve_dev.png', dpi=150); plt.show()


# Cell 11 — Cross-validated alpha choice and paired statistics (development set)
from sklearn.model_selection import StratifiedKFold
from scipy import stats

dev_tab = split.set_index('subject').loc[DEV]
strata = (dev_tab['cohort'] + '_' + dev_tab['failure'].astype(str)).values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
ref_unet = res[res.prior == 'unet_plan_dataset'].set_index('subject')
ref_std = res[res.prior == 'standard_plan'].set_index('subject')
a0 = res[res.prior == 'unet_only'].set_index('subject')

def boot_ci(d, n=4000, seed=0):
    r = np.random.default_rng(seed); idx = r.integers(0, d.size, (n, d.size))
    m = d[idx].mean(1); return np.percentile(m, 2.5), np.percentile(m, 97.5)

summary_rows, chosen_rows, oof_all = [], [], {}
for pname in ['tract', 'shuffled_tract_control', 'wm_control', 'mirrored_tract_control']:
    tab = pd.concat([a0.assign(alpha=0.0), res[res.prior == pname].set_index('subject')])
    oof = pd.Series(np.nan, index=DEV)
    oof_k = {k: pd.Series(np.nan, index=DEV) for k in ['enh_nec', 'full']}
    for f, (tr, te) in enumerate(skf.split(DEV, strata)):
        tr_s, te_s = [DEV[i] for i in tr], [DEV[i] for i in te]
        means = tab.loc[tab.index.isin(tr_s)].groupby('alpha')['cov_enh'].mean()
        best = float(means.idxmax())
        chosen_rows.append({'prior': pname, 'fold': f, 'alpha_chosen': best, 'train_mean_cov_enh': means.max()})
        sel = tab[(tab['alpha'] == best) & tab.index.isin(te_s)]
        oof.loc[sel.index] = sel['cov_enh']
        for k in oof_k: oof_k[k].loc[sel.index] = sel[f'cov_{k}']
    oof_all[pname] = oof
    for refname, ref in [('unet_same_rule', a0), ('unet_plan_dataset', ref_unet), ('standard_plan', ref_std)]:
        for k, series in [('enh', oof), ('enh_nec', oof_k['enh_nec']), ('full', oof_k['full'])]:
            for grp, mask in [('all', np.ones(len(DEV), bool)), ('failure', dev_tab['failure'].values)]:
                ss = np.array(DEV)[mask]
                if ss.size < 3:
                    continue
                x = series.loc[ss].values; y = ref.loc[ss, f'cov_{k}'].values
                dd = 100 * (x - y)
                p = stats.wilcoxon(x, y).pvalue if np.any(dd != 0) else 1.0
                lo, hi = boot_ci(dd)
                summary_rows.append({'prior': pname, 'reference': refname, 'metric': f'cov_{k}', 'group': grp,
                                     'n': ss.size, 'mean_new': 100 * x.mean(), 'mean_ref': 100 * y.mean(),
                                     'mean_diff_pp': dd.mean(), 'ci_low': lo, 'ci_high': hi,
                                     'pct_improved': 100 * (dd > 0).mean(), 'pct_worse': 100 * (dd < 0).mean(),
                                     'wilcoxon_p': p})
summ = pd.DataFrame(summary_rows)
chosen = pd.DataFrame(chosen_rows)
summ.to_csv(OUT / 'cv_summary_dev.csv', index=False)
chosen.to_csv(OUT / 'cv_alpha_chosen.csv', index=False)
pd.DataFrame(oof_all).to_csv(OUT / 'cv_oof_cov_enh_dev.csv')

print('Alpha chosen per fold:'); print(chosen.pivot(index='fold', columns='prior', values='alpha_chosen').to_string())
cols = ['prior', 'group', 'n', 'mean_new', 'mean_ref', 'mean_diff_pp', 'ci_low', 'ci_high', 'pct_improved', 'pct_worse', 'wilcoxon_p']
print('\nPRIMARY: cross-validated enhancing coverage vs U-Net plan built with the same rule (alpha=0)')
print(summ[(summ.metric == 'cov_enh') & (summ.reference == 'unet_same_rule')][cols].round(3).to_string(index=False))
print('\nSecondary: vs dataset U-Net plan (published reference)')
print(summ[(summ.metric == 'cov_enh') & (summ.reference == 'unet_plan_dataset')][cols].round(3).to_string(index=False))
print('\nSecondary: vs standard plan')
print(summ[(summ.metric == 'cov_enh') & (summ.reference == 'standard_plan')][cols].round(3).to_string(index=False))
print('\nSecondary metrics (tract prior vs same-rule U-Net):')
print(summ[(summ.prior == 'tract') & (summ.reference == 'unet_same_rule') & (summ.metric != 'cov_enh')][['metric'] + cols[1:]].round(3).to_string(index=False))
print('\nCohort breakdown, enhancing coverage (%):')
cb = pd.DataFrame({'cohort': dev_tab['cohort'], 'tract': oof_all['tract'], 'unet': a0.loc[DEV, 'cov_enh'],
                   'unet_dataset': ref_unet.loc[DEV, 'cov_enh']})
print((cb.groupby('cohort')[['tract', 'unet', 'unet_dataset']].mean() * 100).round(2).assign(n=cb.groupby('cohort').size()).to_string())


# Cell 12 — Run log and list of saved files
a0_diff = 100 * (a0.loc[DEV, 'cov_enh'] - ref_unet.loc[DEV, 'cov_enh'])
log(f'Same-rule U-Net vs dataset unet_plan on dev, enhancing coverage: mean diff {a0_diff.mean():+.2f} pp, '
    f'median |diff| {a0_diff.abs().median():.2f} pp (dataset plan not reproducible from released unet_pred)')
meta = {'run': STAMP, 'notebook': '03_step4_full_run.ipynb', 'tract_dir': str(TRACT_DIR.relative_to(ROOT)),
        'split_csv': str(SPLIT_CSV.relative_to(ROOT)), 'n_dev': len(DEV), 'alphas': ALPHAS,
        'priors': ['tract', 'shuffled_tract_control', 'wm_control', 'mirrored_tract_control'], 'failure_threshold': 0.5,
        'tumour_mask': 'np.rint(tumor_seg) in {1,2,3} (v3 fix: v2 used exact float equality and lost 89/95 TUM dev masks)',
        'cv': '5-fold StratifiedKFold seed 2026 on cohort x failure', 'test_set_evaluated': False,
        'plan_rule': 'top-V inside binary_fill_holes(t1c_bet_mask), V = dataset standard_plan voxels',
        'unet_score': 'sigmoid(unet_pred logits)', 'primary_reference': 'U-Net same rule (alpha=0)',
        'coverage_rule': '21_baseline.py (unfilled t1c_bet_mask; labels 3 / 1+3 / 1+2+3)'}
(OUT / 'run_config.json').write_text(json.dumps(meta, indent=2))
(OUT / 'run_log.txt').write_text('\n'.join(LOG), encoding='utf-8')
print('\nSaved to Drive:', OUT.relative_to(ROOT))
for p in sorted(OUT.iterdir()):
    print('  ', p.name, f'{p.stat().st_size:,} bytes')
print('Split files:', [p.name for p in sorted(SPLIT_DIR.iterdir())])

