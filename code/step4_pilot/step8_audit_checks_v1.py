# step8_audit_checks_v1.py
# Exploratory audit checks requested before writing (NOT part of analysis plans v1/v2; the test set was already
# opened in plan v1, so every result here is reported as post hoc / exploratory).
# Checks, all 235 subjects (dev and test kept separate):
#   A. Within-shell and within-1-mm-ring AUC of EVERY score (U-Net, LOTI/sbtc, GliODIL, PINN-GBM, rank fusion,
#      consensus k, remaining distance) -> is fusion better than the best single model and than distance?
#   B. Top-V ties for every model and for fusion: how many plan voxels are chosen arbitrarily among tied scores,
#      and the coverage range between strict (> threshold) and inclusive (>= threshold) selection.
#   C. Standard plan: voxels outside the filled brain mask; model coverage re-computed with V_in (in-brain V).
#   D. Voxel spacing of the images (distances assume 1 mm isotropic).
#   E. Exact voxel-wise precision, recall (= coverage) and F1 of every plan (enhancing recurrence).
#   F. Package versions.
# Run with the fresh-session runner:
#   RUN_SCRIPT = 'step8_audit_checks_v1.py'
#   exec(open('/content/drive/MyDrive/Brain Tumor/Code/Step4_Pilot/step5_run_fresh_v2.py').read(), globals())
# Uses from the runner: DATA, ROOT, split, cohort_of, fail_of, load, sigmoid, topv, log, LOG.
import json, time, platform, sys
from datetime import datetime, timezone
import scipy, nibabel
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.stats import rankdata, wilcoxon

OUTA = ROOT / 'Results' / 'audit_checks' / f'audit_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
OUTA.mkdir(parents=True, exist_ok=True)
log(f'Outputs -> {OUTA}')

SUBJ = sorted(split['subject'])
SPLIT_OF = dict(zip(split['subject'], split['split']))
MODELS = ['unet', 'sbtc', 'gliodil', 'pinngbm']
SCORES = MODELS + ['rank_fusion', 'k', 'negdist']
SHELLS = [('inside', -1.0, 0.0), ('0-5', 0.0, 5.0), ('5-10', 5.0, 10.0), ('10-15', 10.0, 15.0),
          ('15-20', 15.0, 20.0), ('20-30', 20.0, 30.0)]
MIN_VOX, MIN_REC = 500, 20          # identical eligibility to analysis plan v2

def auc(score, y):
    # Mann-Whitney AUC with average ranks for ties
    n1 = int(y.sum()); n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def pct_rank(x):
    return rankdata(x, method='average') / x.size

def sel_mask(score, V):
    m = np.zeros(score.size, bool); m[topv(score, V)[0]] = True
    return m

def tie_info(score, V):
    # Plan voxels chosen arbitrarily among scores equal to the top-V threshold, and strict/inclusive selections.
    idx, tie = topv(score, V)
    thr = score[idx].min()
    above = score > thr
    at_thr = score == thr
    n_needed = V - int(above.sum())          # voxels taken from the tied block
    n_block = int(at_thr.sum())
    arbitrary = n_needed if n_block > n_needed else 0
    return {'tie': bool(tie), 'n_tied_block': n_block, 'n_arbitrary': int(arbitrary),
            'frac_arbitrary': arbitrary / V}, above, above | at_thr

spacing_rows, subj_rows, shell_rows, ring_rows = [], [], [], []
t0 = time.time()
for i, s in enumerate(SUBJ, 1):
    d = DATA / s
    # D. voxel spacing of the files used for distances and coverage
    for fn in ['t1c_bet_mask', 'tumor_seg', 'recurrence_preop', 'standard_plan', 'unet_pred']:
        z = nibabel.load(str(d / f'{fn}.nii.gz')).header.get_zooms()[:3]
        spacing_rows.append({'subject': s, 'file': fn, 'sx': float(z[0]), 'sy': float(z[1]), 'sz': float(z[2])})

    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    shape = brain.shape
    bf = binary_fill_holes(brain); b = np.flatnonzero(bf)
    inb = brain.ravel()[b]
    rec = np.rint(load(d / 'recurrence_preop.nii.gz')).ravel()[b]
    y_all = (rec == 3) & inb
    n_enh = int(y_all.sum())
    seg = np.rint(load(d / 'tumor_seg.nii.gz'))
    tum = np.isin(seg, [1, 2, 3]); assert tum.any(), f'{s}: empty tumour'
    union = bf | tum
    lo_ = np.maximum(np.argwhere(union).min(0) - 2, 0); hi_ = np.minimum(np.argwhere(union).max(0) + 3, shape)
    sl = tuple(slice(a, c) for a, c in zip(lo_, hi_))
    loc = tuple(x - q.start for x, q in zip(np.unravel_index(b, shape), sl))
    dist = distance_transform_edt(~tum[sl])[loc]

    std_full = load(d / 'standard_plan.nii.gz') > 0
    V = int(std_full.sum())
    std = std_full.ravel()[b]
    V_in = int(std.sum())                              # standard-plan voxels inside the filled brain mask
    pub = (load(d / 'unet_plan.nii.gz') > 0).ravel()[b]

    score = {'unet': sigmoid(load(d / 'unet_pred.nii.gz').ravel()[b])}
    for m in MODELS[1:]:
        a = load(d / f'{m}_pred.nii.gz'); assert a.shape == shape
        score[m] = a.astype(np.float64).ravel()[b]
    score['rank_fusion'] = np.mean([pct_rank(score[m]) for m in MODELS], axis=0)
    plans = {m: sel_mask(score[m], V) for m in MODELS + ['rank_fusion']}
    k = np.sum([plans[m] for m in MODELS], axis=0).astype(np.int8)
    score['k'] = k.astype(float)
    score['negdist'] = -dist

    sp, co = SPLIT_OF[s], cohort_of[s]
    r = {'subject': s, 'split': sp, 'cohort': co, 'failure': bool(fail_of[s]), 'V': V, 'V_in': V_in,
         'frac_std_outside_brain': 1 - V_in / V, 'n_enh': n_enh}
    # B. ties + coverage range; C. coverage with V_in; E. precision / F1
    for m in MODELS + ['rank_fusion']:
        ti, strict, incl = tie_info(score[m], V)
        for kk_, vv in ti.items():
            r[f'{m}|{kk_}'] = vv
        r[f'{m}|cov'] = (y_all & plans[m]).sum() / n_enh if n_enh else np.nan
        r[f'{m}|cov_strict'] = (y_all & strict).sum() / n_enh if n_enh else np.nan
        r[f'{m}|cov_inclusive'] = (y_all & incl).sum() / n_enh if n_enh else np.nan
        r[f'{m}|cov_Vin'] = (y_all & sel_mask(score[m], V_in)).sum() / n_enh if n_enh else np.nan
    for p, sel in {'standard': std, 'unet_published': pub, **plans}.items():
        tp = int((y_all & sel).sum()); npl = int(sel.sum())
        prec = tp / npl if npl else np.nan
        recl = tp / n_enh if n_enh else np.nan
        r[f'{p}|plan_vox_in_brain'] = npl
        r[f'{p}|precision'] = prec
        r[f'{p}|recall'] = recl
        r[f'{p}|f1'] = 2 * prec * recl / (prec + recl) if (n_enh and tp) else 0.0
    subj_rows.append(r)

    # A. within-shell and within-ring AUC of every score
    for name, a_, c_ in SHELLS:
        m_ = (dist > a_) & (dist <= c_) if name != 'inside' else (dist == 0)
        yy = y_all[m_]; nv, nr = int(m_.sum()), int(yy.sum())
        ok = nv >= MIN_VOX and nr >= MIN_REC and nr < nv
        row = {'subject': s, 'split': sp, 'cohort': co, 'shell': name, 'n_vox': nv, 'n_rec': nr, 'eligible': ok}
        for sc in SCORES:
            row[f'auc_{sc}'] = auc(score[sc][m_], yy) if ok else np.nan
        shell_rows.append(row)
    ring = np.ceil(dist).astype(int)
    for rr in range(1, 31):
        m_ = ring == rr
        yy = y_all[m_]; nv, nr = int(m_.sum()), int(yy.sum())
        if nv >= MIN_VOX and nr >= MIN_REC and nr < nv:
            row = {'subject': s, 'split': sp, 'cohort': co, 'ring_mm': rr, 'n_rec': nr}
            for sc in SCORES:
                row[f'auc_{sc}'] = auc(score[sc][m_], yy)
            ring_rows.append(row)
    if i % 25 == 0:
        log(f'  {i}/{len(SUBJ)} subjects  {(time.time()-t0)/60:.1f} min')

SP = pd.DataFrame(spacing_rows); SP.to_csv(OUTA / 'voxel_spacing.csv', index=False)
PS = pd.DataFrame(subj_rows); PS.to_csv(OUTA / 'per_subject_checks.csv', index=False)
SH = pd.DataFrame(shell_rows); SH.to_csv(OUTA / 'shell_auc_all_scores_long.csv', index=False)
RG = pd.DataFrame(ring_rows); RG.to_csv(OUTA / 'ring_auc_all_scores_long.csv', index=False)
log(f'Voxel analysis done in {(time.time()-t0)/60:.1f} min')

# Consistency with the earlier locked runs (must be ~0; reported, not fatal)
FE_RUNS = sorted(p for p in (ROOT / 'Results' / 'final_eval').glob('final_*') if (p / 'per_subject.csv').exists())
if FE_RUNS:
    FE = pd.read_csv(FE_RUNS[-1] / 'per_subject.csv').set_index('subject')
    q = PS.set_index('subject')
    for m in MODELS + ['rank_fusion']:
        log(f'check vs {FE_RUNS[-1].name}: {m} enh coverage max |diff| = '
            f'{(q[f"{m}|cov"] - FE.loc[q.index, f"{m}|enh"]).abs().max():.2e}')
    log(f'check: standard recall vs final_eval max |diff| = '
        f'{(q["standard|recall"] - FE.loc[q.index, "standard|enh"]).abs().max():.2e}')
CD_RUNS = sorted(p for p in (ROOT / 'Results' / 'consensus_distance').glob('consdist_*')
                 if (p / 'shell_auc_long.csv').exists())
if CD_RUNS:
    CD = pd.read_csv(CD_RUNS[-1] / 'shell_auc_long.csv').set_index(['subject', 'shell'])
    q = SH.set_index(['subject', 'shell'])
    for c in ['k', 'negdist', 'fusion']:
        mine = q['auc_rank_fusion'] if c == 'fusion' else q[f'auc_{c}']
        log(f'check vs {CD_RUNS[-1].name}: auc_{c} max |diff| = {(mine - CD.loc[q.index, f"auc_{c}"]).abs().max():.2e}')

# ------------------------------------------------------------------ summaries
pd.set_option('display.width', 250)

def boot_ci(v, n=4000, seed=0):
    v = np.asarray(v, float); rr = np.random.default_rng(seed)
    m = v[rr.integers(0, v.size, (n, v.size))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def patient_auc(df, col):
    q = df.dropna(subset=[col])
    return q.groupby('subject').apply(lambda g: np.average(g[col], weights=g['n_rec']), include_groups=False)

def summarise(df, label):
    out = []
    for sp in ['dev', 'test']:
        q = df[df.split == sp]
        per = pd.DataFrame({sc: patient_auc(q, f'auc_{sc}') for sc in SCORES})
        for sc in SCORES:
            v = per[sc].dropna(); lo, hi = boot_ci(v)
            out.append({'split': sp, 'region': label, 'score': sc, 'n': int(v.size), 'mean_auc': v.mean(),
                        'ci_low': lo, 'ci_high': hi})
        # paired comparisons on patients with all scores
        pc = per.dropna()
        for a_, b_ in [('rank_fusion', 'negdist'), ('rank_fusion', 'unet'), ('rank_fusion', 'k'),
                       ('unet', 'negdist'), ('k', 'negdist')] + [(m, 'negdist') for m in MODELS[1:]]:
            dd = pc[a_] - pc[b_]; lo, hi = boot_ci(dd)
            out.append({'split': sp, 'region': label, 'score': f'{a_} - {b_}', 'n': int(dd.size),
                        'mean_auc': dd.mean(), 'ci_low': lo, 'ci_high': hi,
                        'p_wilcoxon': wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0})
    return out

el = SH[SH.eligible]
S = pd.DataFrame(summarise(el, 'all shells') + summarise(el[el.shell != 'inside'], 'outside tumour shells')
                 + summarise(el[el.shell == 'inside'], 'inside tumour') + summarise(RG, '1-mm rings'))
S.to_csv(OUTA / 'auc_summary.csv', index=False)

tie_cols = [c for c in PS.columns if c.endswith('|frac_arbitrary')]
T = PS.groupby('split')[tie_cols].describe(percentiles=[0.5, 0.9]).T
T.to_csv(OUTA / 'ties_summary.csv')
cov_cols = [c for c in PS.columns if c.endswith(('|cov', '|cov_strict', '|cov_inclusive', '|cov_Vin'))]
C = PS.groupby('split')[cov_cols].mean().T * 100
C.to_csv(OUTA / 'coverage_checks_summary.csv')
pf = [c for c in PS.columns if c.endswith(('|precision', '|recall', '|f1'))]
PF = PS.groupby('split')[pf].mean().T * 100
PF.to_csv(OUTA / 'precision_f1_summary.csv')

print('\n=== D. Voxel spacing (mm): unique values ===')
print(SP[['sx', 'sy', 'sz']].drop_duplicates().to_string(index=False))
print('\n=== C. Standard plan outside the filled brain mask ===')
print(PS.groupby('split')['frac_std_outside_brain'].describe(percentiles=[0.5, 0.9, 0.99]).round(4).to_string())
print(f"subjects with >1% outside: {(PS.frac_std_outside_brain > 0.01).sum()}")
print('\n=== B. Fraction of each plan chosen arbitrarily among tied scores ===')
print(T.round(4).to_string())
print('\n=== B/C. Mean enhancing coverage (%): plan, strict, inclusive, with V_in ===')
print(C.round(2).to_string())
print('\n=== E. Mean precision / recall / F1 (%) ===')
print(PF.round(2).to_string())
print('\n=== A. AUC summary ===')
print(S.round(4).to_string(index=False))

env = {'python': sys.version.split()[0], 'platform': platform.platform(), 'numpy': np.__version__,
       'pandas': pd.__version__, 'scipy': scipy.__version__, 'nibabel': nibabel.__version__}
(OUTA / 'run_meta.json').write_text(json.dumps({'script': 'step8_audit_checks_v1.py', 'status': 'exploratory, post hoc',
    'env': env, 'run_utc': datetime.now(timezone.utc).isoformat()}, indent=2))
(OUTA / 'run_log.txt').write_text('\n'.join(LOG))
print('\nEnvironment:', env)
print('Saved:', [p.name for p in sorted(OUTA.iterdir())])
