# step9_reviewer_checks_v1.py
# Reviewer-response checks (post hoc / exploratory; NOT part of analysis plans v1/v2).
# All 235 subjects, development and test reported separately. Nothing here changes earlier results.
#   B3. White-matter probability (wm_pbmap) as a second reference score beside distance,
#       within 1-mm rings, outside-tumour shells and the inside-tumour region.
#   C1. Ring width sensitivity: AUC within 2-mm and 3-mm rings (1-mm rings recomputed for reference).
#   B6. Consensus k = 4 versus a concentric plan of the SAME volume (top-Vk voxels by distance to the
#       tumour core, i.e. a smaller uniform margin), and versus rank fusion at the same volume.
#   C3. Second comparator: whole tumour (labels 1-3) + 20 mm inside the brain mask; its volume and coverage,
#       and every model plan at the comparator's own volume.
#   B4. Voxel Dice between our U-Net plan and the published (dataset) U-Net plan.
#   B5. ADC availability: which subjects have ADC in predict_gbm_adc_pet.tar.gz (names only, nothing
#       extracted), and U-Net coverage gain and ring AUC by ADC availability, within each centre.
#   D3. Optional: re-summaries without the IDH-mutant subjects listed in IDH_MUTANT (set in the notebook).
# Run with the fresh-session runner:
#   RUN_SCRIPT = 'step9_reviewer_checks_v1.py'
#   exec(open('/content/drive/MyDrive/Brain Tumor/Code/Step4_Pilot/step5_run_fresh_v2.py').read(), globals())
# Uses from the runner: DATA, ROOT, REPO_ID, REPO_TYPE, REV, HF_DIR, split, cohort_of, fail_of, load,
# sigmoid, topv, log, LOG.
import json, time, platform, sys, tarfile
from datetime import datetime, timezone
from pathlib import Path
import scipy, nibabel
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.stats import rankdata, wilcoxon, mannwhitneyu

IDH_MUTANT = list(globals().get('IDH_MUTANT', []))
OUT9 = ROOT / 'Results' / 'reviewer_checks' / f'rc_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
OUT9.mkdir(parents=True, exist_ok=True)
log(f'Outputs -> {OUT9}')
log(f'IDH-mutant subjects to exclude in D3: {IDH_MUTANT if IDH_MUTANT else "none given (D3 skipped)"}')

SUBJ = sorted(split['subject'])
SPLIT_OF = dict(zip(split['subject'], split['split']))
MODELS = ['unet', 'sbtc', 'gliodil', 'pinngbm']
SCORES = MODELS + ['rank_fusion', 'k', 'negdist', 'wm']
SHELLS = [('inside', -1.0, 0.0), ('0-5', 0.0, 5.0), ('5-10', 5.0, 10.0), ('10-15', 10.0, 15.0),
          ('15-20', 15.0, 20.0), ('20-30', 20.0, 30.0)]
RING_WIDTHS = [1, 2, 3]
MIN_VOX, MIN_REC = 500, 20          # identical eligibility to analysis plan v2 and step 8
WT_MARGIN = 20.0                    # mm, second comparator (whole tumour + 20 mm)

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
    m = np.zeros(score.size, bool)
    if V > 0:
        m[topv(score, V)[0]] = True
    return m

def covr(y, sel):
    n = int(y.sum())
    return (y & sel).sum() / n if n else np.nan

# ------------------------------------------------------------------ B5: ADC availability (names only)
adc_subjects, adc_note = set(), ''
try:
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    adc_tar = Path(hf_hub_download(REPO_ID, 'predict_gbm_adc_pet.tar.gz', repo_type=REPO_TYPE,
                                   revision=REV, local_dir=str(HF_DIR)))
    names = []
    with tarfile.open(adc_tar, mode='r|gz') as tf:
        for m in tf:
            if m.isfile():
                names.append(m.name)
    adc_names = [n for n in names if 'adc' in Path(n).name.lower()]
    for n in adc_names:
        for part in Path(n).parts:
            if part in SPLIT_OF:
                adc_subjects.add(part)
    log(f'ADC archive: {len(names)} files, {len(adc_names)} with "adc" in the name, '
        f'{len(adc_subjects)} of our 235 subjects matched ({(time.time()-t0)/60:.1f} min)')
    log('First ADC file names (for checking the matching): ' + ' | '.join(adc_names[:8]))
    pd.DataFrame({'file': names}).to_csv(OUT9 / 'adc_pet_archive_listing.csv', index=False)
    if not adc_subjects:
        adc_note = 'no ADC file could be matched to our subject IDs; B5 skipped'
except Exception as e:                      # B5 is optional; the rest must still run
    adc_note = f'ADC archive could not be read ({type(e).__name__}: {e}); B5 skipped'
if adc_note:
    log('B5: ' + adc_note)

# ------------------------------------------------------------------ per-subject voxel pass
subj_rows, shell_rows, ring_rows = [], [], []
t0 = time.time()
for i, s in enumerate(SUBJ, 1):
    d = DATA / s
    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    shape = brain.shape
    bf = binary_fill_holes(brain); b = np.flatnonzero(bf)
    inb = brain.ravel()[b]
    rec = np.rint(load(d / 'recurrence_preop.nii.gz')).ravel()[b]
    y_all = (rec == 3) & inb
    seg = np.rint(load(d / 'tumor_seg.nii.gz'))
    tum = np.isin(seg, [1, 2, 3]); assert tum.any(), f'{s}: empty tumour'
    core = np.isin(seg, [1, 3])
    union = bf | tum
    lo_ = np.maximum(np.argwhere(union).min(0) - 2, 0); hi_ = np.minimum(np.argwhere(union).max(0) + 3, shape)
    sl = tuple(slice(a, c) for a, c in zip(lo_, hi_))
    loc = tuple(x - q.start for x, q in zip(np.unravel_index(b, shape), sl))
    dist = distance_transform_edt(~tum[sl])[loc]                      # to whole pre-op tumour (as in the paper)
    dist_core = distance_transform_edt(~core[sl])[loc] if core.any() else dist

    std_full = load(d / 'standard_plan.nii.gz') > 0
    V = int(std_full.sum())
    std = std_full.ravel()[b]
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
    wm = load(d / 'wm_pbmap.nii.gz'); assert wm.shape == shape
    score['wm'] = wm.astype(np.float64).ravel()[b]

    sp, co = SPLIT_OF[s], cohort_of[s]
    r = {'subject': s, 'split': sp, 'cohort': co, 'failure': bool(fail_of[s]), 'adc': s in adc_subjects,
         'V': V, 'n_enh': int(y_all.sum())}
    r['standard|cov'] = covr(y_all, std)
    for m in MODELS + ['rank_fusion']:
        r[f'{m}|cov'] = covr(y_all, plans[m])

    # B4: Dice between our U-Net plan and the published U-Net plan (both inside the filled brain mask)
    a_, b_ = plans['unet'], pub
    r['dice_unet_vs_published'] = 2 * (a_ & b_).sum() / (a_.sum() + b_.sum()) if (a_.sum() + b_.sum()) else np.nan

    # B6: consensus k = 4 versus a concentric plan and rank fusion of the same volume
    k4 = k == 4
    Vk = int(k4.sum())
    r['Vk4'] = Vk
    r['Vk4_over_V'] = Vk / V if V else np.nan
    r['k4|cov'] = covr(y_all, k4)
    r['concentric_at_Vk4|cov'] = covr(y_all, sel_mask(-dist_core, Vk))
    r['rank_fusion_at_Vk4|cov'] = covr(y_all, sel_mask(score['rank_fusion'], Vk))
    # sanity check: a concentric plan at V should behave like the standard plan
    r['concentric_at_V|cov'] = covr(y_all, sel_mask(-dist_core, V))

    # C3: whole tumour + 20 mm comparator, and every model at that comparator's volume
    wt20 = (dist <= WT_MARGIN) & inb
    Vw = int(wt20.sum())
    r['V_wt20'] = Vw
    r['V_wt20_over_V'] = Vw / V if V else np.nan
    r['wt20|cov'] = covr(y_all, wt20)
    for m in MODELS + ['rank_fusion']:
        r[f'{m}_at_Vwt20|cov'] = covr(y_all, sel_mask(score[m], Vw))
    subj_rows.append(r)

    # B3 / C1: AUC of every score (now including wm) in shells and in 1-, 2- and 3-mm rings
    for name, lo, hi in SHELLS:
        m_ = (dist > lo) & (dist <= hi) if name != 'inside' else (dist == 0)
        yy = y_all[m_]; nv, nr = int(m_.sum()), int(yy.sum())
        ok = nv >= MIN_VOX and nr >= MIN_REC and nr < nv
        row = {'subject': s, 'split': sp, 'cohort': co, 'shell': name, 'n_vox': nv, 'n_rec': nr, 'eligible': ok}
        for sc in SCORES:
            row[f'auc_{sc}'] = auc(score[sc][m_], yy) if ok else np.nan
        shell_rows.append(row)
    for w in RING_WIDTHS:
        ring = np.ceil(dist / w).astype(int)
        for rr in range(1, int(30 // w) + 1):
            m_ = ring == rr
            yy = y_all[m_]; nv, nr = int(m_.sum()), int(yy.sum())
            if nv >= MIN_VOX and nr >= MIN_REC and nr < nv:
                row = {'subject': s, 'split': sp, 'cohort': co, 'width_mm': w, 'ring': rr, 'n_rec': nr}
                for sc in SCORES:
                    row[f'auc_{sc}'] = auc(score[sc][m_], yy)
                ring_rows.append(row)
    if i % 25 == 0:
        log(f'  {i}/{len(SUBJ)} subjects  {(time.time()-t0)/60:.1f} min')

PS = pd.DataFrame(subj_rows); PS.to_csv(OUT9 / 'per_subject_rc.csv', index=False)
SH = pd.DataFrame(shell_rows); SH.to_csv(OUT9 / 'shell_auc_rc_long.csv', index=False)
RG = pd.DataFrame(ring_rows); RG.to_csv(OUT9 / 'ring_auc_rc_long.csv', index=False)
log(f'Voxel pass done in {(time.time()-t0)/60:.1f} min')

# ------------------------------------------------------------------ consistency checks (reported, not fatal)
FE_RUNS = sorted(p for p in (ROOT / 'Results' / 'final_eval').glob('final_*') if (p / 'per_subject.csv').exists())
if FE_RUNS:
    FE = pd.read_csv(FE_RUNS[-1] / 'per_subject.csv').set_index('subject')
    q = PS.set_index('subject')
    for m in MODELS + ['rank_fusion']:
        log(f'check vs {FE_RUNS[-1].name}: {m} coverage max |diff| = '
            f'{(q[f"{m}|cov"] - FE.loc[q.index, f"{m}|enh"]).abs().max():.2e}')
r1 = RG[RG.width_mm == 1]
AU_RUNS = sorted(p for p in (ROOT / 'Results' / 'audit_checks').glob('audit_*')
                 if (p / 'ring_auc_all_scores_long.csv').exists())
if AU_RUNS:
    A8 = pd.read_csv(AU_RUNS[-1] / 'ring_auc_all_scores_long.csv').set_index(['subject', 'ring_mm'])
    q = r1.set_index(['subject', 'ring'])
    common = q.index.intersection(A8.index)
    log(f'check vs {AU_RUNS[-1].name}: 1-mm ring rows {len(common)} common of {len(q)} / {len(A8)}; '
        f'auc_unet max |diff| = {(q.loc[common, "auc_unet"] - A8.loc[common, "auc_unet"]).abs().max():.2e}')
log(f'check: concentric plan at V vs standard plan coverage, mean |diff| = '
    f'{(PS["concentric_at_V|cov"] - PS["standard|cov"]).abs().mean()*100:.2f} pp '
    f'(small but non-zero is expected: the standard plan expands the core and is clipped to the brain mask)')

# ------------------------------------------------------------------ summaries
pd.set_option('display.width', 250)

def boot_ci(v, n=4000, seed=0):
    v = np.asarray(v, float)
    if v.size == 0:
        return np.nan, np.nan
    rr = np.random.default_rng(seed)
    m = v[rr.integers(0, v.size, (n, v.size))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = p.size
    adj = np.empty(m); run = 0.0
    for j, idx in enumerate(o):
        run = max(run, (m - j) * p[idx]); adj[idx] = min(1.0, run)
    return adj

def wil(dd):
    dd = np.asarray(dd, float)
    return wilcoxon(dd).pvalue if dd.size and np.any(dd != 0) else 1.0

def patient_auc(df, col):
    q = df.dropna(subset=[col])
    return q.groupby('subject').apply(lambda g: np.average(g[col], weights=g['n_rec']), include_groups=False)

def auc_summary(df, label, exclude=()):
    out = []
    df = df[~df.subject.isin(exclude)]
    for sp in ['dev', 'test']:
        q = df[df.split == sp]
        per = pd.DataFrame({sc: patient_auc(q, f'auc_{sc}') for sc in SCORES})
        for sc in SCORES:
            v = per[sc].dropna(); lo, hi = boot_ci(v)
            out.append({'split': sp, 'region': label, 'comparison': sc, 'n': int(v.size), 'estimate': v.mean(),
                        'ci_low': lo, 'ci_high': hi, 'p': np.nan, 'family': 'auc'})
        pc = per.dropna()
        for ref in ['negdist', 'wm']:
            fam = []
            for a_ in MODELS + ['rank_fusion', 'k']:
                dd = pc[a_] - pc[ref]; lo, hi = boot_ci(dd)
                fam.append({'split': sp, 'region': label, 'comparison': f'{a_} - {ref}', 'n': int(dd.size),
                            'estimate': dd.mean(), 'ci_low': lo, 'ci_high': hi, 'p': wil(dd), 'family': f'vs {ref}'})
            ph = holm([f['p'] for f in fam])
            for f, h in zip(fam, ph):
                f['p_holm'] = h
            out += fam
    return out

el = SH[SH.eligible]
regions = [(RG[RG.width_mm == w], f'{w}-mm rings') for w in RING_WIDTHS] + \
          [(el[el.shell != 'inside'], 'outside-tumour shells'), (el[el.shell == 'inside'], 'inside tumour')]
S = pd.DataFrame([x for df, lab in regions for x in auc_summary(df, lab)])
S.to_csv(OUT9 / 'B3_C1_auc_summary.csv', index=False)

def paired_rows(a, b, label, df):
    out = []
    for sp in ['dev', 'test']:
        q = df[df.split == sp][[a, b]].dropna()
        dd = (q[a] - q[b]) * 100; lo, hi = boot_ci(dd)
        out.append({'split': sp, 'comparison': label, 'n': len(q), 'mean_a_%': q[a].mean() * 100,
                    'mean_b_%': q[b].mean() * 100, 'diff_pp': dd.mean(), 'ci_low': lo, 'ci_high': hi,
                    'a_better': int((dd > 0.05).sum()), 'equal': int((dd.abs() <= 0.05).sum()),
                    'a_worse': int((dd < -0.05).sum()), 'p': wil(dd)})
    return out

pk = PS[PS.Vk4 > 0]
B6 = pd.DataFrame(paired_rows('k4|cov', 'concentric_at_Vk4|cov', 'k=4 vs concentric plan, same volume', pk)
                  + paired_rows('rank_fusion_at_Vk4|cov', 'concentric_at_Vk4|cov',
                                'rank fusion vs concentric plan, k=4 volume', pk)
                  + paired_rows('k4|cov', 'rank_fusion_at_Vk4|cov', 'k=4 vs rank fusion, same volume', pk))
B6.to_csv(OUT9 / 'B6_consensus_matched_volume.csv', index=False)

C3 = pd.DataFrame(paired_rows('wt20|cov', 'standard|cov', 'WT+20mm vs standard (different volumes)', PS)
                  + sum([paired_rows(f'{m}_at_Vwt20|cov', 'wt20|cov', f'{m} vs WT+20mm, same volume', PS)
                         for m in MODELS + ['rank_fusion']], []))
C3['p_holm'] = np.nan
for sp in ['dev', 'test']:
    idx = C3[(C3.split == sp) & C3.comparison.str.contains('same volume')].index
    C3.loc[idx, 'p_holm'] = holm(C3.loc[idx, 'p'])
C3.to_csv(OUT9 / 'C3_second_comparator.csv', index=False)
VOL = PS.groupby('split')[['V_wt20_over_V', 'Vk4_over_V']].describe(percentiles=[0.25, 0.5, 0.75]).T
VOL.to_csv(OUT9 / 'volume_ratios.csv')

B4 = PS.groupby(['split', 'cohort'])['dice_unet_vs_published'].describe(percentiles=[0.1, 0.5, 0.9])
B4.to_csv(OUT9 / 'B4_dice_unet_vs_published.csv')

B5 = pd.DataFrame()
if adc_subjects:
    r1p = patient_auc(r1, 'auc_unet').rename('ring1_auc_unet')
    r1d = patient_auc(r1, 'auc_negdist').rename('ring1_auc_negdist')
    X = PS.set_index('subject').join([r1p, r1d])
    X['unet_gain_pp'] = (X['unet|cov'] - X['standard|cov']) * 100
    X['ring1_unet_minus_dist'] = X['ring1_auc_unet'] - X['ring1_auc_negdist']
    rows = []
    for (sp, co), g in X.groupby(['split', 'cohort']):
        for col in ['unet_gain_pp', 'ring1_unet_minus_dist']:
            a_, b_ = g.loc[g.adc, col].dropna(), g.loc[~g.adc, col].dropna()
            p = mannwhitneyu(a_, b_).pvalue if len(a_) and len(b_) else np.nan
            rows.append({'split': sp, 'cohort': co, 'measure': col, 'n_adc': len(a_), 'n_no_adc': len(b_),
                         'mean_adc': a_.mean(), 'mean_no_adc': b_.mean(), 'p_mannwhitney': p})
    B5 = pd.DataFrame(rows)
    B5.to_csv(OUT9 / 'B5_adc_availability.csv', index=False)
    X[['split', 'cohort', 'adc']].to_csv(OUT9 / 'adc_flag_per_subject.csv')

D3 = pd.DataFrame()
if IDH_MUTANT:
    missing = [s for s in IDH_MUTANT if s not in SPLIT_OF]
    log(f'D3: {len(IDH_MUTANT)} IDs given, not found in our cohort: {missing}')
    D3 = pd.DataFrame([x for df, lab in regions[:1] + regions[3:4] for x in auc_summary(df, lab, exclude=IDH_MUTANT)])
    D3.to_csv(OUT9 / 'D3_auc_without_idh_mutant.csv', index=False)

print('\n=== B3 / C1: AUC by region (estimate = mean per-patient AUC or mean difference) ===')
print(S.round(4).to_string(index=False))
print('\n=== B6: consensus k = 4 at matched volume (coverage %, enhancing recurrence) ===')
print(B6.round(3).to_string(index=False))
print('\n=== C3: second comparator, whole tumour + 20 mm ===')
print(C3.round(3).to_string(index=False))
print('\n=== Volume ratios (to the standard plan volume V) ===')
print(VOL.round(3).to_string())
print('\n=== B4: Dice, our U-Net plan vs published U-Net plan ===')
print(B4.round(3).to_string())
if len(B5):
    print('\n=== B5: by ADC availability, within centre ===')
    print(B5.round(4).to_string(index=False))
if len(D3):
    print('\n=== D3: AUC without IDH-mutant subjects ===')
    print(D3.round(4).to_string(index=False))

env = {'python': sys.version.split()[0], 'platform': platform.platform(), 'numpy': np.__version__,
       'pandas': pd.__version__, 'scipy': scipy.__version__, 'nibabel': nibabel.__version__}
(OUT9 / 'run_meta.json').write_text(json.dumps({'script': 'step9_reviewer_checks_v1.py',
    'status': 'exploratory, post hoc (reviewer checks)', 'idh_mutant_excluded_in_D3': IDH_MUTANT,
    'adc_note': adc_note, 'env': env, 'run_utc': datetime.now(timezone.utc).isoformat()}, indent=2))
(OUT9 / 'run_log.txt').write_text('\n'.join(LOG))
print('\nEnvironment:', env)
print('Saved:', [p.name for p in sorted(OUT9.iterdir())])
