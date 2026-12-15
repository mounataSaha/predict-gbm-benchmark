# step7_consensus_distance_v1.py
# Post-hoc, separately locked analysis (Results/plans/analysis_plan_v2.md): does agreement between the four model plans
# stratify enhancing recurrence WITHIN distance shells around the tumour? Development set first, then test set.
# Run with the fresh-session runner:
#   RUN_SCRIPT = 'step7_consensus_distance_v1.py'
#   exec(open('/content/drive/MyDrive/Brain Tumor/Code/Step4_Pilot/step5_run_fresh_v2.py').read(), globals())
# Uses from the runner: DATA, ROOT, split, cohort_of, fail_of, load, sigmoid, topv, log, LOG.
import json, time, hashlib
from datetime import datetime, timezone
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.stats import rankdata, wilcoxon

PLAN_FILE = ROOT / 'Results' / 'plans' / 'analysis_plan_v2.md'
assert PLAN_FILE.is_file(), 'analysis_plan_v2.md not found in Results/plans — stop and report.'
PLAN_SHA = hashlib.sha256(PLAN_FILE.read_bytes()).hexdigest()
FE_RUNS = sorted(p for p in (ROOT / 'Results' / 'final_eval').glob('final_*') if (p / 'per_subject.csv').exists())
assert FE_RUNS, 'final_eval per_subject.csv (plan v1 run) not found.'
FE = pd.read_csv(FE_RUNS[-1] / 'per_subject.csv').set_index('subject')
OUTC = ROOT / 'Results' / 'consensus_distance' / f'consdist_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
OUTC.mkdir(parents=True, exist_ok=True)
log(f'Outputs -> {OUTC}\nAnalysis plan v2 sha256: {PLAN_SHA}\nPlan-v1 results used for example selection: {FE_RUNS[-1].name}')

SUBJ = sorted(split['subject'])
SPLIT_OF = dict(zip(split['subject'], split['split']))
MODELS = ['unet', 'sbtc', 'gliodil', 'pinngbm']
SHELLS = [('inside', -1.0, 0.0), ('0-5', 0.0, 5.0), ('5-10', 5.0, 10.0), ('10-15', 10.0, 15.0),
          ('15-20', 15.0, 20.0), ('20-30', 20.0, 30.0)]
MIN_VOX, MIN_REC = 500, 20

# pre-specified example patients (test set of plan v1)
te = FE[FE.split == 'test']
ex_a = (te['rank_fusion|enh'] - te['rank_fusion|enh'].median()).abs().idxmin()
tf = te[te.failure.astype(str).str.lower() == 'true']
ex_b = (tf['unet|enh'] - tf['rank_fusion|enh']).idxmax()
EXAMPLES = {ex_a: 'typical', ex_b: 'failure_unet_gain'}
log(f'Example patients: {EXAMPLES}')

def auc(score, y):
    # Mann-Whitney AUC with average ranks for ties
    n1 = int(y.sum()); n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def pct_rank(x):
    return rankdata(x, method='average') / x.size

shell_rows, ring_rows, dens_rows = [], [], []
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
    union = bf | tum
    lo_ = np.maximum(np.argwhere(union).min(0) - 2, 0); hi_ = np.minimum(np.argwhere(union).max(0) + 3, shape)
    sl = tuple(slice(a, c) for a, c in zip(lo_, hi_))
    loc = tuple(x - q.start for x, q in zip(np.unravel_index(b, shape), sl))
    dist = distance_transform_edt(~tum[sl])[loc]
    V = int((load(d / 'standard_plan.nii.gz') > 0).sum())
    score = {'unet': sigmoid(load(d / 'unet_pred.nii.gz').ravel()[b])}
    for m in MODELS[1:]:
        a = load(d / f'{m}_pred.nii.gz'); assert a.shape == shape
        score[m] = a.astype(np.float64).ravel()[b]
    k = np.zeros(b.size, np.int8)
    for m in MODELS:
        idx, _ = topv(score[m], V); k[idx] += 1
    fusion = np.mean([pct_rank(score[m]) for m in MODELS], axis=0)
    sp, co = SPLIT_OF[s], cohort_of[s]

    for name, a_, c_ in SHELLS:
        m_ = (dist > a_) & (dist <= c_) if name != 'inside' else (dist == 0)
        yy = y_all[m_]; nv, nr = int(m_.sum()), int(yy.sum())
        for kk in range(5):
            mk = k[m_] == kk
            dens_rows.append({'subject': s, 'split': sp, 'cohort': co, 'shell': name, 'k': kk,
                              'vox': int(mk.sum()), 'rec': int((yy & mk).sum())})
        ok = nv >= MIN_VOX and nr >= MIN_REC and nr < nv
        shell_rows.append({'subject': s, 'split': sp, 'cohort': co, 'shell': name, 'n_vox': nv, 'n_rec': nr,
                           'eligible': ok,
                           'auc_k': auc(k[m_].astype(float), yy) if ok else np.nan,
                           'auc_negdist': auc(-dist[m_], yy) if ok else np.nan,
                           'auc_fusion': auc(fusion[m_], yy) if ok else np.nan})
    # sensitivity: 1-mm rings outside the tumour, 0-30 mm
    ring = np.ceil(dist).astype(int)
    for rr in range(1, 31):
        m_ = ring == rr
        yy = y_all[m_]; nv, nr = int(m_.sum()), int(yy.sum())
        if nv >= MIN_VOX and nr >= MIN_REC and nr < nv:
            ring_rows.append({'subject': s, 'split': sp, 'cohort': co, 'ring_mm': rr, 'n_rec': nr,
                              'auc_k': auc(k[m_].astype(float), yy)})

    if s in EXAMPLES:
        rec3 = y_all.copy()
        def vol(v):
            # scatter values defined on the filled-brain voxels b back to the full grid
            z = np.zeros(int(np.prod(shape)), np.float32); z[b] = v
            return z.reshape(shape)
        recv = vol(rec3.astype(np.float32))
        zsl = int(np.argmax(recv.sum(axis=(0, 1))))
        np.savez_compressed(OUTC / f'example_{EXAMPLES[s]}_{s}.npz', z=zsl,
                            wm=load(d / 'wm_pbmap.nii.gz')[:, :, zsl].astype(np.float32),
                            seg=seg[:, :, zsl].astype(np.int8), rec=recv[:, :, zsl].astype(np.int8),
                            k=vol(k.astype(np.float32))[:, :, zsl].astype(np.int8),
                            standard=(load(d / 'standard_plan.nii.gz') > 0)[:, :, zsl],
                            unet=vol(np.bincount(topv(score['unet'], V)[0], minlength=b.size).astype(np.float32))[:, :, zsl] > 0,
                            brain=bf[:, :, zsl])
        log(f'  saved example slice for {s} ({EXAMPLES[s]}), z={zsl}')
    if i % 25 == 0:
        log(f'  {i}/{len(SUBJ)} subjects  {(time.time()-t0)/60:.1f} min')

SH = pd.DataFrame(shell_rows); SH.to_csv(OUTC / 'shell_auc_long.csv', index=False)
RG = pd.DataFrame(ring_rows); RG.to_csv(OUTC / 'ring_auc_long.csv', index=False)
DN = pd.DataFrame(dens_rows); DN.to_csv(OUTC / 'shell_k_density_long.csv', index=False)
log(f'Voxel analysis done in {(time.time()-t0)/60:.1f} min')

def patient_auc(df, col, wcol='n_rec'):
    q = df.dropna(subset=[col])
    return q.groupby('subject').apply(lambda g: np.average(g[col], weights=g[wcol]), include_groups=False)

def boot_ci(v, n=4000, seed=0):
    rr = np.random.default_rng(seed); idx = rr.integers(0, v.size, (n, v.size)); m = v[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def h4(v, label):
    v = np.asarray(v.dropna(), float)
    lo, hi = boot_ci(v)
    p = wilcoxon(v - 0.5).pvalue if np.any(v != 0.5) else 1.0
    return {'analysis': label, 'n_patients': int(v.size), 'mean_auc': v.mean(), 'median_auc': np.median(v),
            'ci_low': lo, 'ci_high': hi, 'pct_patients_auc_gt_0.5': 100 * (v > 0.5).mean(), 'p': p}

res = []
for sp in ['dev', 'test']:
    q = SH[(SH.split == sp) & SH.eligible]
    res.append({'split': sp, **h4(patient_auc(q, 'auc_k'), 'H4 consensus k, distance-controlled (shells)')})
    res.append({'split': sp, **h4(patient_auc(RG[RG.split == sp], 'auc_k'), 'sensitivity: k within 1-mm rings')})
    res.append({'split': sp, **h4(patient_auc(q, 'auc_negdist'), 'reference: remaining distance within shells')})
    res.append({'split': sp, **h4(patient_auc(q, 'auc_fusion'), 'reference: rank-fusion score within shells')})
    for co in ['TUM', 'LUMIERE', 'RHUH']:
        res.append({'split': sp, **h4(patient_auc(q[q.cohort == co], 'auc_k'), f'H4 by centre: {co}')})
R = pd.DataFrame(res); R.to_csv(OUTC / 'h4_results.csv', index=False)

shell_sum = SH[SH.eligible].groupby(['split', 'shell']).agg(n_patients=('subject', 'nunique'),
                                                            mean_auc_k=('auc_k', 'mean'),
                                                            mean_auc_negdist=('auc_negdist', 'mean'),
                                                            mean_auc_fusion=('auc_fusion', 'mean'))
shell_sum.to_csv(OUTC / 'shell_auc_summary.csv')
dens = DN.groupby(['split', 'shell', 'k'])[['vox', 'rec']].sum()
dens['density_per_1000'] = 1000 * dens['rec'] / dens['vox'].clip(lower=1)
dens.to_csv(OUTC / 'shell_k_density_summary.csv')

pd.set_option('display.width', 250)
for sp in ['dev', 'test']:
    print(f'\n=== {sp.upper()}: distance-controlled consensus AUC (patient level) ===')
    print(R[R.split == sp].drop(columns='split').round(4).to_string(index=False))
print('\n=== Mean AUC per shell (eligible patient-shells) ===')
print(shell_sum.round(3).to_string())
print('\n=== Recurrence density per 1000 voxels by shell and k ===')
print(dens['density_per_1000'].unstack('k').round(2).to_string())
for sp in ['dev', 'test']:
    r = R[(R.split == sp) & (R.analysis.str.startswith('H4 consensus'))].iloc[0]
    log(f'[{sp}] H4: mean AUC {r.mean_auc:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}], p={r.p:.2e}')
rd, rt = [R[(R.split == sp) & R.analysis.str.startswith('H4 consensus')].iloc[0] for sp in ['dev', 'test']]
verdict = ('REPLICATED: consensus stratifies recurrence beyond distance in both sets.'
           if (rd.mean_auc > 0.5 and rd.p < 0.05 and rt.mean_auc > 0.5 and rt.p < 0.05)
           else 'NOT REPLICATED: see per-set results.')
print('\nVERDICT (pre-specified rule):', verdict); log(f'Verdict: {verdict}')
(OUTC / 'run_meta.json').write_text(json.dumps({'script': 'step7_consensus_distance_v1.py', 'plan_sha256': PLAN_SHA,
    'plan_v1_run': FE_RUNS[-1].name, 'examples': EXAMPLES, 'verdict': verdict,
    'run_utc': datetime.now(timezone.utc).isoformat()}, indent=2))
(OUTC / 'run_log.txt').write_text('\n'.join(LOG))
print('\nSaved:', [p.name for p in sorted(OUTC.iterdir())])
