# step6_final_eval_v1.py
# Final, pre-registered evaluation on the development (164) AND locked test (71) sets — run ONCE.
# Plan: Results/plans/analysis_plan_v1.md (must exist on Drive; its sha256 is recorded in the outputs).
# Run with the fresh-session runner:
#   RUN_SCRIPT = 'step6_final_eval_v1.py'
#   exec(open('/content/drive/MyDrive/Brain Tumor/Code/Step4_Pilot/step5_run_fresh_v2.py').read(), globals())
# Uses from the runner: DATA, ROOT, split, cohort_of, fail_of, load, sigmoid, topv, log, LOG.
import json, time, hashlib
from datetime import datetime
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.stats import rankdata, wilcoxon

PLAN_FILE = ROOT / 'Results' / 'plans' / 'analysis_plan_v1.md'
assert PLAN_FILE.is_file(), 'analysis_plan_v1.md not found in Results/plans — stop and report.'
PLAN_SHA = hashlib.sha256(PLAN_FILE.read_bytes()).hexdigest()
OUTE = ROOT / 'Results' / 'final_eval' / f'final_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
OUTE.mkdir(parents=True, exist_ok=True)
log(f'Final evaluation outputs -> {OUTE}\nAnalysis plan sha256: {PLAN_SHA}')

SUBJ = sorted(split['subject'])
SPLIT_OF = dict(zip(split['subject'], split['split']))
log(f"Subjects: {len(SUBJ)} (dev {sum(v == 'dev' for v in SPLIT_OF.values())}, test {sum(v == 'test' for v in SPLIT_OF.values())})")
missing = [s for s in SUBJ if not (DATA / s).is_dir()]
assert not missing, f'Subjects missing from the extracted data: {missing[:5]}'
RECDEF = {'enh': [3], 'enh_nec': [1, 3], 'full': [1, 2, 3]}
MODELS = ['unet', 'sbtc', 'gliodil', 'pinngbm']
GROWTH = ['sbtc', 'gliodil', 'pinngbm']
BINS = [('0-5', -1.0, 5.0), ('5-15', 5.0, 15.0), ('15-30', 15.0, 30.0), ('>30', 30.0, 1e9)]
MIN_BIN_VOX = 50
FRACS = [round(0.50 + 0.05 * i, 2) for i in range(15)]          # 0.50 ... 1.20

def pct_rank(x):
    return rankdata(x, method='average') / x.size

def top_sel(score, V):
    idx, tie = topv(score, V)
    sel = np.zeros(score.size, bool); sel[idx] = True
    return sel, tie

rows, binrows, consrows = [], [], []
t0 = time.time()
for i, s in enumerate(SUBJ, 1):
    d = DATA / s
    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    shape = brain.shape
    bf = binary_fill_holes(brain); b = np.flatnonzero(bf)
    inb = brain.ravel()[b]
    rec = np.rint(load(d / 'recurrence_preop.nii.gz')).ravel()[b]
    tg = {k: np.isin(rec, v) & inb for k, v in RECDEF.items()}
    seg = np.rint(load(d / 'tumor_seg.nii.gz'))
    tum = np.isin(seg, [1, 2, 3]); assert tum.any(), f'{s}: empty tumour'
    # distance to the pre-operative tumour (0 inside), on a crop that holds the brain and the tumour
    union = bf | tum
    lo_ = np.maximum(np.argwhere(union).min(0) - 2, 0); hi_ = np.minimum(np.argwhere(union).max(0) + 3, shape)
    sl = tuple(slice(a, c) for a, c in zip(lo_, hi_))
    loc = tuple(x - q.start for x, q in zip(np.unravel_index(b, shape), sl))
    dtum = distance_transform_edt(~tum[sl])[loc]

    std = load(d / 'standard_plan.nii.gz') > 0
    V = int(std.sum()); assert V > 0
    plans = {'standard': std.ravel()[b], 'unet_published': (load(d / 'unet_plan.nii.gz') > 0).ravel()[b]}
    score = {'unet': sigmoid(load(d / 'unet_pred.nii.gz').ravel()[b])}
    for m in GROWTH:
        a = load(d / f'{m}_pred.nii.gz')
        assert a.shape == shape, f'{s}: {m}_pred off-grid'
        score[m] = a.astype(np.float64).ravel()[b]
    ranks = {m: pct_rank(score[m]) for m in MODELS}
    score['rank_fusion'] = np.mean([ranks[m] for m in MODELS], axis=0)
    ties = {}
    for m in MODELS + ['rank_fusion']:
        plans[m], ties[m] = top_sel(score[m], V)

    r = {'subject': s, 'split': SPLIT_OF[s], 'cohort': cohort_of[s], 'failure': bool(fail_of[s]), 'V': V,
         'tie_unet': ties['unet'], 'tie_fusion': ties['rank_fusion']}
    for k, t in tg.items():
        n = t.sum(); r[f'n_{k}'] = int(n)
        for p, sel in plans.items():
            r[f'{p}|{k}'] = (t & sel).sum() / n if n else np.nan
    r['volratio_unet_published'] = plans['unet_published'].sum() / V
    # volume curve (enhancing)
    n = tg['enh'].sum()
    for fr in FRACS:
        Vf = max(1, int(round(fr * V)))
        for m in ['rank_fusion', 'unet']:
            sel, _ = top_sel(score[m], Vf)
            r[f'vc|{m}|{fr:.2f}'] = (tg['enh'] & sel).sum() / n if n else np.nan
    rows.append(r)

    # distance-stratified coverage (enhancing)
    for name, a_, c_ in BINS:
        inbin = tg['enh'] & (dtum > a_) & (dtum <= c_)
        nb = int(inbin.sum())
        br = {'subject': s, 'split': SPLIT_OF[s], 'failure': bool(fail_of[s]), 'bin': name, 'n_vox': nb}
        for p, sel in plans.items():
            br[p] = (inbin & sel).sum() / nb if nb else np.nan
        binrows.append(br)

    # consensus of the four model plans
    k = np.sum([plans[m] for m in MODELS], axis=0)
    for kk in range(5):
        m_ = k == kk
        consrows.append({'subject': s, 'split': SPLIT_OF[s], 'k': kk, 'vox': int(m_.sum()),
                         'enh_in_k': int((tg['enh'] & m_).sum()), 'enh_total': int(n)})
    if i % 25 == 0:
        log(f'  {i}/{len(SUBJ)} subjects  {(time.time()-t0)/60:.1f} min')

T = pd.DataFrame(rows).set_index('subject'); T.to_csv(OUTE / 'per_subject.csv')
B = pd.DataFrame(binrows); B.to_csv(OUTE / 'distance_bins_long.csv', index=False)
C = pd.DataFrame(consrows); C.to_csv(OUTE / 'consensus_long.csv', index=False)
log(f'Per-subject evaluation done in {(time.time()-t0)/60:.1f} min')

# ---------------- statistics ----------------
def boot(dd, n=4000, seed=0):
    rr = np.random.default_rng(seed); idx = rr.integers(0, dd.size, (n, dd.size)); m = dd[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def paired(a, ref, label, sp):
    ok = ~(np.isnan(a) | np.isnan(ref)); a, ref = np.asarray(a)[ok], np.asarray(ref)[ok]
    dd = 100 * (a - ref); lo, hi = boot(dd)
    p = wilcoxon(a, ref).pvalue if np.any(dd != 0) else 1.0
    return {'split': sp, 'test': label, 'n': int(ok.sum()), 'mean_a_%': 100 * a.mean(), 'mean_ref_%': 100 * ref.mean(),
            'diff_pp': dd.mean(), 'ci_low': lo, 'ci_high': hi, 'pct_a_better': 100 * (dd > 0).mean(), 'p': p}

PLAN_NAMES = ['standard', 'unet_published', 'unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion']
hyp = []
for sp in ['dev', 'test']:
    t = T[T.split == sp]
    hyp.append(paired(t['rank_fusion|enh'].values, t['unet|enh'].values, 'H1 rank_fusion vs unet', sp))
    hyp.append(paired(t['rank_fusion|enh'].values, t['unet_published|enh'].values, 'H2 rank_fusion vs unet_published', sp))
    bb = B[(B.split == sp) & (B.n_vox >= MIN_BIN_VOX)].copy()
    bb['growth_mean'] = bb[GROWTH].mean(axis=1)
    for lab, binname, a, ref in [('H3a 15-30 unet vs growth', '15-30', 'unet', 'growth_mean'),
                                 ('H3b >30 unet vs growth', '>30', 'unet', 'growth_mean'),
                                 ('H3c 0-5 growth vs unet', '0-5', 'growth_mean', 'unet')]:
        q = bb[bb.bin == binname]
        hyp.append(paired(q[a].values, q[ref].values, lab, sp) if len(q) > 5 else
                   {'split': sp, 'test': lab, 'n': len(q), 'p': np.nan})
H = pd.DataFrame(hyp)
for sp in ['dev', 'test']:                     # Holm over the five pre-registered tests, per split
    m = (H.split == sp) & H['p'].notna(); p = H.loc[m, 'p'].values
    order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for rank, j in enumerate(order):
        run = max(run, (len(p) - rank) * p[j]); adj[j] = min(run, 1.0)
    H.loc[m, 'p_holm'] = adj                   # tests that could not be run keep p_holm = NaN
H['direction_ok'] = H['diff_pp'] > 0
H.to_csv(OUTE / 'hypotheses.csv', index=False)

summ = []
for sp in ['dev', 'test']:
    t = T[T.split == sp]
    for grp, mask in [('all', np.ones(len(t), bool)), ('failure', t.failure.values), ('non-failure', ~t.failure.values)] + \
                     [(c, (t.cohort == c).values) for c in ['TUM', 'LUMIERE', 'RHUH']]:
        for k in RECDEF:
            row = {'split': sp, 'group': grp, 'target': k, 'n': int(mask.sum())}
            for p in PLAN_NAMES:
                row[p] = 100 * t.loc[mask, f'{p}|{k}'].mean()
            if k == 'enh':
                row['oracle'] = 100 * t.loc[mask, [f'{p}|enh' for p in PLAN_NAMES]].max(axis=1).mean()
            summ.append(row)
S = pd.DataFrame(summ); S.to_csv(OUTE / 'coverage_summary.csv', index=False)

binsum = (B[B.n_vox >= MIN_BIN_VOX].groupby(['split', 'bin'])[PLAN_NAMES].mean() * 100)
binsum['n_patients'] = B[B.n_vox >= MIN_BIN_VOX].groupby(['split', 'bin']).size()
binsum.to_csv(OUTE / 'distance_bins_summary.csv')

cons = C.groupby(['split', 'k'])[['vox', 'enh_in_k']].sum()
cons['share_volume_%'] = 100 * cons['vox'] / cons.groupby(level=0)['vox'].transform('sum')
cons['share_enh_%'] = 100 * cons['enh_in_k'] / cons.groupby(level=0)['enh_in_k'].transform('sum')
cons['enh_density_per_1000vox'] = 1000 * cons['enh_in_k'] / cons['vox'].clip(lower=1)
cons.to_csv(OUTE / 'consensus_summary.csv')

vc = []
for sp in ['dev', 'test']:
    t = T[T.split == sp]; std_mean = 100 * t['standard|enh'].mean()
    for fr in FRACS:
        vc.append({'split': sp, 'frac_V': fr, 'rank_fusion': 100 * t[f'vc|rank_fusion|{fr:.2f}'].mean(),
                   'unet': 100 * t[f'vc|unet|{fr:.2f}'].mean(), 'standard_at_1.0': std_mean})
VC = pd.DataFrame(vc); VC.to_csv(OUTE / 'volume_curve.csv', index=False)
for sp in ['dev', 'test']:
    q = VC[(VC.split == sp) & (VC.rank_fusion >= VC['standard_at_1.0'])]
    log(f'[{sp}] smallest volume fraction where rank fusion reaches standard coverage: '
        f'{q.frac_V.min() if len(q) else "not reached"}')

pd.set_option('display.width', 250)
for sp in ['dev', 'test']:
    print(f'\n=== {sp.upper()}: enhancing coverage (%) ===')
    print(S[(S.split == sp) & (S.target == 'enh')].drop(columns=['split', 'target']).round(2).to_string(index=False))
print('\n=== PRE-REGISTERED HYPOTHESES (Holm over 5 tests per split) ===')
print(H.round(4).to_string(index=False))
print('\n=== Distance-stratified enhancing coverage (%), patients with >= 50 voxels in the bin ===')
print(binsum.round(2).to_string())
print('\n=== Consensus of the four model plans ===')
print(cons.round(2).to_string())
print('\n=== Secondary targets ===')
print(S[(S.target != 'enh') & (S.group == 'all')].drop(columns=['group']).round(2).to_string(index=False))
log(f'Tie flags: U-Net {int(T.tie_unet.sum())}, fusion {int(T.tie_fusion.sum())} subjects; '
    f'published U-Net volume ratio median {T.volratio_unet_published.median():.3f}')

meta = {'script': 'step6_final_eval_v1.py', 'analysis_plan_sha256': PLAN_SHA, 'n_dev': int((T.split == 'dev').sum()),
        'n_test': int((T.split == 'test').sum()), 'test_set_evaluated': True, 'run_utc': datetime.utcnow().isoformat()}
(OUTE / 'run_meta.json').write_text(json.dumps(meta, indent=2))
(OUTE / 'run_log.txt').write_text('\n'.join(LOG))
print('\nSaved:', [p.name for p in sorted(OUTE.iterdir())])
