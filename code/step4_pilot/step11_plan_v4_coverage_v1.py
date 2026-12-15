# step11_plan_v4_coverage_v1.py
# Post hoc plan-level check (plan: Results/plans/analysis_plan_v4.md, hashed before the run; every number is post hoc / exploratory).
# Question: at equal plan volume, does an anatomy-only plan cover as much enhancing recurrence as the model plans?
# Needs the finished step10 run (its local cache /content/sc_cache and its Drive output folder). Run in the SAME Colab runtime:
#   RUN_SCRIPT = 'step11_plan_v4_coverage_v1.py'
#   exec(open('/content/drive/MyDrive/Brain Tumor/Code/Step4_Pilot/step5_run_fresh_v2.py').read(), globals())
# Uses from the runner: ROOT, split, log, LOG, np, pd, Path, hashlib. Everything else is defined here.
import json, time, warnings
import multiprocessing as mp
from datetime import datetime, timezone
import scipy
from scipy.stats import wilcoxon

warnings.filterwarnings('ignore')
_OV4 = globals().get('RC_OVERRIDE4', {})                    # only used by the synthetic test harness
N_BOOT4 = _OV4.get('N_BOOT', 4000)                          # bootstrap resamples, seed 0
N_WORKERS4 = _OV4.get('N_WORKERS', 2)
MARGIN_PP = 2.0                                             # equivalence margin fixed in plan v4
FR4 = [round(0.50 + 0.01 * i, 2) for i in range(71)]        # 0.50 ... 1.20 of V
MODELS4 = ['unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion']
PLAN4 = ['dcore', 'anat', 'anat_nl', 'anat_loco'] + MODELS4 + [f'anat+{m}' for m in MODELS4]
CENTRES4 = ['TUM', 'LUMIERE', 'RHUH']
NICE4 = {'unet': 'U-Net', 'sbtc': 'LOTI', 'gliodil': 'GliODIL', 'pinngbm': 'PINN-GBM', 'rank_fusion': 'Rank fusion'}

PLAN_FILE4 = ROOT / 'Results' / 'plans' / 'analysis_plan_v4.md'
assert PLAN_FILE4.is_file(), 'analysis_plan_v4.md not found in Results/plans - stop and report.'
PLAN_SHA4 = hashlib.sha256(PLAN_FILE4.read_bytes()).hexdigest()
CACHE4 = Path(_OV4.get('CACHE', '/content/sc_cache'))
_src = sorted(p for p in (ROOT / 'Results' / 'supervisor_checks').glob('sc_*') if (p / 'DONE').exists())
assert _src, 'No finished step10 run (sc_*/DONE) found on Drive - run step10 first.'
SRC4 = Path(_OV4['SC_RUN']) if _OV4.get('SC_RUN') else _src[-1]
OUT4 = ROOT / 'Results' / 'plan_v4_checks' / f'p4_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
OUT4.mkdir(parents=True, exist_ok=True)
(OUT4 / 'plan_sha256.txt').write_text(PLAN_SHA4)
log(f'Plan v4 checks. Source run {SRC4.name}; outputs -> {OUT4}\nAnalysis plan v4 sha256: {PLAN_SHA4}\nscipy {scipy.__version__}')

T4 = pd.read_csv(SRC4 / 'pp_coverage.csv').set_index('subject')
T4['failure'] = T4['failure'].astype(bool)
SUBJ4 = list(T4.index)
miss = [s for s in SUBJ4 if not ((CACHE4 / f'{s}.npz').exists() and (CACHE4 / f'{s}_scores.npz').exists())]
assert not miss, (f'{len(miss)} cache files are missing in {CACHE4} (first: {miss[:3]}). The Colab runtime was probably reset: '
                  'run the step10 cell again (it rebuilds the cache and skips the finished Drive outputs), then this cell.')


# ---------------------------------------------------------------- statistics (same conventions as step10)
def boot_ci4(v, seed=0):
    v = np.asarray(v, float)
    if v.size == 0:
        return (np.nan,) * 4
    rr = np.random.default_rng(seed)
    m = v[rr.integers(0, v.size, (N_BOOT4, v.size))].mean(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(np.percentile(m, 5)), float(np.percentile(m, 95)))


def holm4(p):
    p = np.asarray(p, float); out = np.full(p.shape, np.nan); ok = ~np.isnan(p); q = p[ok]
    order = np.argsort(q); adj = np.empty_like(q); run = 0.0
    for rank, j in enumerate(order):
        run = max(run, (len(q) - rank) * q[j]); adj[j] = min(run, 1.0)
    out[ok] = adj
    return out


def pair_cov4(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b)); dd = 100 * (a - b)[ok]
    if dd.size < 3:
        return {'n': int(dd.size), 'mean_a_%': np.nan, 'mean_b_%': np.nan, 'diff_pp': np.nan, 'ci_low': np.nan, 'ci_high': np.nan,
                'ci90_low': np.nan, 'ci90_high': np.nan, 'equiv_pm2pp': False, 'pct_a_better': np.nan, 'p': np.nan}
    lo, hi, lo90, hi90 = boot_ci4(dd)
    return {'n': int(dd.size), 'mean_a_%': float(100 * a[ok].mean()), 'mean_b_%': float(100 * b[ok].mean()), 'diff_pp': float(dd.mean()),
            'ci_low': lo, 'ci_high': hi, 'ci90_low': lo90, 'ci90_high': hi90,
            'equiv_pm2pp': bool(lo90 > -MARGIN_PP and hi90 < MARGIN_PP), 'pct_a_better': float(100 * (dd > 0).mean()),
            'p': float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0}


# ---------------------------------------------------------------- stage A: per-patient coverage curves of every plan (like-for-like candidate domain)
def _plan_scores(z, zs):
    sc = {'dcore': -z['dc'].astype(np.float64), 'unet': z['pr_unet'], 'sbtc': z['pr_sbtc'], 'gliodil': z['pr_gliodil'],
          'pinngbm': z['pr_pinngbm'], 'rank_fusion': z['fusion']}
    for key in ('anat', 'anat_nl', 'anat_loco'):
        if key in zs.files:
            sc[key] = zs[key]
    for m in MODELS4:
        sc[f'anat+{m}'] = zs[f'anat+{m}']
    return sc


def _curve(score, y, n, V):
    """Enhancing coverage of the top-V' voxels for every fraction V' = f x V (nested plans from one sort of the top 1.2 x V voxels)."""
    N = score.size
    vmax = min(N, max(1, int(round(max(FR4) * V))))
    idx = np.argpartition(-score, vmax - 1)[:vmax] if vmax < N else np.arange(N)
    idx = idx[np.argsort(-score[idx], kind='stable')]
    cum = np.cumsum(y[idx])
    return {fr: (cum[max(1, min(vmax, int(round(fr * V)))) - 1] / n if n else np.nan) for fr in FR4}


def patient4(s):
    z = np.load(CACHE4 / f'{s}.npz'); zs = np.load(CACHE4 / f'{s}_scores.npz')
    y = z['y']; n = int(z['rec_flat'].size); V = int(T4.loc[s, 'V'])
    row = {'subject': s, 'n_enh_cache': n, 'n_dom': int(y.size)}
    for nm, sc in _plan_scores(z, zs).items():
        cv = _curve(np.asarray(sc, np.float64), y, n, V)
        for fr in FR4:
            row[f'{nm}|{fr:.2f}'] = cv[fr]
    return row


def stageA():
    f = OUT4 / 'p4_curves.csv'
    t0 = time.time(); res = []
    if N_WORKERS4 > 1:
        with mp.get_context('fork').Pool(N_WORKERS4) as pool:
            for i, r in enumerate(pool.imap(patient4, SUBJ4, chunksize=1), 1):
                res.append(r)
                if i % 25 == 0:
                    log(f'  coverage curves: {i}/{len(SUBJ4)} patients, {(time.time() - t0) / 60:.1f} min')
    else:
        for i, s in enumerate(SUBJ4, 1):
            res.append(patient4(s))
            if i % 25 == 0:
                log(f'  coverage curves: {i}/{len(SUBJ4)} patients, {(time.time() - t0) / 60:.1f} min')
    C = pd.DataFrame(res).set_index('subject')
    C.to_csv(f)
    log(f'Coverage curves done in {(time.time() - t0) / 60:.1f} min')
    return C


# ---------------------------------------------------------------- stage B: statistics
def build_table(C):
    T = T4[['split', 'cohort', 'failure', 'V', 'n_enh', 'standard|enh', 'unet_published|enh'] + [f'{m}|enh' for m in MODELS4]].copy()
    T.columns = [c if '|' not in c else c.replace('|enh', '_table5') for c in T.columns]
    T = T.rename(columns={'standard_table5': 'standard'})
    for c in C.columns:
        if '|' in c:
            T[c] = C[c].reindex(T.index)
    T['n_enh_cache'] = C['n_enh_cache'].reindex(T.index)
    return T


def sub_sets(T):
    return [('dev', T[T.split == 'dev']), ('test', T[T.split == 'test']), ('pooled', T)]


def family_rows(T, fam, a_names, ref):
    rows = []
    for sp, t in sub_sets(T):
        ps = []
        for a in a_names:
            ca = f'{a}|1.00' if f'{a}|1.00' in t else a
            cb = f'{ref}|1.00' if f'{ref}|1.00' in t else ref
            ps.append(pair_cov4(t[ca].values, t[cb].values) if (ca in t and cb in t) else pair_cov4([], []))
        adj = holm4([x['p'] for x in ps])
        for a, x, h in zip(a_names, ps, adj):
            rows.append({'family': fam, 'split': sp, 'a': a, 'reference': ref, **x, 'p_holm': h})
    return rows


def all_pairs(T):
    rows = []
    rows += family_rows(T, '1_model_minus_anat', MODELS4, 'anat')
    rows += family_rows(T, '2_model_minus_anat_nl', MODELS4, 'anat_nl')
    rows += family_rows(T, '3_added_value_anat+model_minus_anat', [f'anat+{m}' for m in MODELS4], 'anat')
    for m in MODELS4:
        rows += family_rows(T, f'4_anat+{m}_minus_{m}', [f'anat+{m}'], m)
    rows += family_rows(T, '5_minus_dcore', ['anat'] + MODELS4, 'dcore')
    rows += family_rows(T, '6_minus_standard_table5', ['anat'] + MODELS4, 'standard')
    return pd.DataFrame(rows)


def mean_table(T):
    rows = []
    cols = ['standard', 'dcore', 'anat', 'anat_nl', 'anat_loco'] + MODELS4 + [f'anat+{m}' for m in MODELS4]
    for sp, t in sub_sets(T):
        for c in cols:
            cc = f'{c}|1.00' if f'{c}|1.00' in t else c
            if cc not in t:
                continue
            v = t[cc].dropna().values
            lo, hi, _, _ = boot_ci4(100 * v) if v.size else (np.nan,) * 4
            rows.append({'split': sp, 'plan': c, 'n': int(v.size), 'mean_cov_%': float(100 * v.mean()) if v.size else np.nan, 'ci_low': lo, 'ci_high': hi})
        for m in MODELS4:
            if f'{m}_table5' in t:
                v = t[f'{m}_table5'].dropna().values
                lo, hi, _, _ = boot_ci4(100 * v) if v.size else (np.nan,) * 4
                rows.append({'split': sp, 'plan': f'{m} (Table 5, whole brain)', 'n': int(v.size), 'mean_cov_%': float(100 * v.mean()), 'ci_low': lo, 'ci_high': hi})
    return pd.DataFrame(rows)


def volume_saved(T):
    rows, bands = [], []
    for sp in ('dev', 'test'):
        t = T[T.split == sp]; std = t['standard'].values
        for nm in ['rank_fusion', 'unet', 'anat', 'anat_nl', 'anat+rank_fusion', 'dcore']:
            M = t[[f'{nm}|{fr:.2f}' for fr in FR4]].values
            ok = ~(np.isnan(M).any(1) | np.isnan(std)); Mo, so = M[ok], std[ok]; n = len(so)
            mean_c = Mo.mean(0); target = so.mean()
            hit = np.flatnonzero(mean_c >= target)
            point = FR4[hit[0]] if hit.size else np.nan
            rg = np.random.default_rng(0); cross = []; lo_b, hi_b = [], []
            for c0 in range(0, N_BOOT4, 250):
                m_ = min(250, N_BOOT4 - c0)
                idx = rg.integers(0, n, (m_, n))
                mc = Mo[idx].mean(1); ms = so[idx].mean(1)
                okk = mc >= ms[:, None]
                first = np.where(okk.any(1), okk.argmax(1), -1)
                cross += [FR4[j] if j >= 0 else np.nan for j in first]
                lo_b.append(np.percentile(mc, 2.5, axis=0)); hi_b.append(np.percentile(mc, 97.5, axis=0))
            cross = np.array(cross, float)
            rows.append({'split': sp, 'plan': nm, 'n': n, 'standard_mean_cov_%': 100 * target, 'cov_at_1.00V_%': 100 * mean_c[FR4.index(1.0)],
                         'crossing_volume_fraction': point, 'volume_saved_%': 100 * (1 - point) if point == point else np.nan,
                         'ci_low_fraction': float(np.nanpercentile(cross, 2.5)) if np.isfinite(cross).any() else np.nan,
                         'ci_high_fraction': float(np.nanpercentile(cross, 97.5)) if np.isfinite(cross).any() else np.nan,
                         'share_resamples_reaching': float(np.isfinite(cross).mean())})
            bl, bh = np.mean(lo_b, axis=0), np.mean(hi_b, axis=0)       # average of chunk percentiles (band for the figure only)
            for j, fr in enumerate(FR4):
                bands.append({'split': sp, 'plan': nm, 'fraction': fr, 'mean_cov_%': 100 * mean_c[j], 'band_low_%': 100 * bl[j], 'band_high_%': 100 * bh[j],
                              'standard_mean_cov_%': 100 * target})
    return pd.DataFrame(rows), pd.DataFrame(bands)


def groups_block(T):
    rows = []
    defs = [('all', lambda t: np.ones(len(t), bool)), ('failure', lambda t: t.failure.values), ('non-failure', lambda t: ~t.failure.values)] + \
           [(c, (lambda c: lambda t: (t.cohort == c).values)(c)) for c in CENTRES4]
    for sp in ('dev', 'test'):
        t0_ = T[T.split == sp]
        for gname, fn in defs:
            t = t0_[fn(t0_)]
            if len(t) < 3:
                continue
            r = {'split': sp, 'group': gname, 'n': len(t)}
            for c in ['standard', 'dcore', 'anat', 'rank_fusion', 'unet', 'anat+rank_fusion']:
                cc = f'{c}|1.00' if f'{c}|1.00' in t else c
                r[f'{c}_%'] = float(100 * t[cc].mean())
            for a, b in (('rank_fusion', 'anat'), ('unet', 'anat'), ('anat+rank_fusion', 'anat'), ('rank_fusion', 'dcore')):
                x = pair_cov4(t[f'{a}|1.00'].values, t[f'{b}|1.00'].values)
                r[f'{a}_minus_{b}_pp'] = x['diff_pp']; r[f'{a}_minus_{b}_ci'] = f'[{x["ci_low"]:+.2f}, {x["ci_high"]:+.2f}]'; r[f'{a}_minus_{b}_p'] = x['p']
            rows.append(r)
    return pd.DataFrame(rows)


def decision(P):
    def passed(split, fam, a):
        q = P[(P.split == split) & (P.family == fam) & (P.a == a)]
        if q.empty:
            return False
        r = q.iloc[0]
        return bool(r.ci_low > 0 and r.p_holm < 0.05)
    c1 = passed('test', '1_model_minus_anat', 'rank_fusion')
    c2 = passed('test', '3_added_value_anat+model_minus_anat', 'anat+rank_fusion')
    q = P[(P.split == 'test') & (P.family == '1_model_minus_anat') & (P.a == 'rank_fusion')].iloc[0]
    eq = bool(q.equiv_pm2pp)
    if c1 or c2:
        wording = 'model scores add coverage beyond anatomy at equal volume (name which of C1/C2 passed)'
    elif eq:
        wording = 'the anatomy-only plan reaches equivalent coverage (rank fusion minus anatomy inside +-2 pp, 90% CI)'
    else:
        wording = 'no difference shown and the interval is too wide to claim equivalence'
    return {'rule': 'test set, enhancing coverage at 1.00 x V, like-for-like domain; success = lower 95% bootstrap CI > 0 and Holm p < 0.05',
            'C1_rank_fusion_beats_anat_plan': c1, 'C2_anat_plus_rank_fusion_beats_anat_plan': c2,
            'rank_fusion_minus_anat_pp_test': float(q.diff_pp), 'ci95_test': [float(q.ci_low), float(q.ci_high)],
            'ci90_test': [float(q.ci90_low), float(q.ci90_high)], 'equivalent_within_2pp': eq,
            'single_models_beat_anat_plan_test': {m: passed('test', '1_model_minus_anat', m) for m in MODELS4},
            'wording': wording}


def stageB(C):
    T = build_table(C)
    # ---- checks
    bad = int((T['n_enh_cache'] != T['n_enh']).sum())
    log(f'check: enhancing-recurrence voxels in the cache equal n_enh of the step10 table for all patients: differences = {bad}')
    assert bad == 0, 'Cache and coverage table disagree - stop and report.'
    for sp in ('dev', 'test'):
        t = T[T.split == sp]
        log(f'check [{sp}]: dcore plan mean coverage {100 * t["dcore|1.00"].mean():.2f}% vs standard plan {100 * t["standard"].mean():.2f}% (the standard plan is a 15 mm margin around the core)')
        for m in ('rank_fusion', 'unet'):
            d = 100 * (t[f'{m}|1.00'] - t[f'{m}_table5'])
            log(f'check [{sp}]: {m} like-for-like (<= 30 mm) minus Table-5 plan: mean {d.mean():+.3f} pp, max |diff| {d.abs().max():.3f} pp')
    T.to_csv(OUT4 / 'p4_per_patient.csv')
    P = all_pairs(T); P.to_csv(OUT4 / 'p4_pairs.csv', index=False)
    M = mean_table(T); M.to_csv(OUT4 / 'p4_means.csv', index=False)
    VS, BD = volume_saved(T); VS.to_csv(OUT4 / 'p4_volume_saved.csv', index=False); BD.to_csv(OUT4 / 'p4_curve_bands.csv', index=False)
    G = groups_block(T); G.to_csv(OUT4 / 'p4_groups.csv', index=False)
    dec = decision(P); (OUT4 / 'p4_decision.json').write_text(json.dumps(dec, indent=2))
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print('\n=== PLAN V4: mean enhancing coverage at 1.00 x V (like-for-like: plan chosen among voxels inside / within 30 mm of the tumour) ===')
    print(M[M.split.isin(['dev', 'test'])].pivot(index='plan', columns='split', values='mean_cov_%').round(2).to_string())
    print('\n--- test set: plan minus anatomy-only plan (pp, [95% CI], Holm p; equivalent = 90% CI inside +-2 pp) ---')
    q = P[(P.split == 'test') & P.family.isin(['1_model_minus_anat', '3_added_value_anat+model_minus_anat'])].copy()
    q['diff'] = q.apply(lambda r: f'{r.diff_pp:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] p={r.p_holm:.3g}{" EQUIV" if r.equiv_pm2pp else ""}', axis=1)
    print(q[['family', 'a', 'diff']].to_string(index=False))
    print('\n--- development set (does not decide): plan minus anatomy-only plan ---')
    q = P[(P.split == 'dev') & P.family.isin(['1_model_minus_anat', '3_added_value_anat+model_minus_anat'])].copy()
    q['diff'] = q.apply(lambda r: f'{r.diff_pp:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] p={r.p_holm:.3g}', axis=1)
    print(q[['family', 'a', 'diff']].to_string(index=False))
    print('\n--- test set: model plan minus distance-only plan (dcore) and minus the Table-5 standard plan ---')
    q = P[(P.split == 'test') & P.family.isin(['5_minus_dcore', '6_minus_standard_table5'])].copy()
    q['diff'] = q.apply(lambda r: f'{r.diff_pp:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] p={r.p_holm:.3g}', axis=1)
    print(q.pivot(index='a', columns='family', values='diff').to_string())
    print('\n=== VOLUME SAVED at equal coverage (smallest fraction of V that reaches the standard plan mean coverage; descriptive) ===')
    print(VS.round(3).to_string(index=False))
    print('\n=== FAILURE GROUP AND CENTRES (descriptive only; the failure flag is defined from the standard plan\'s own coverage) ===')
    cols = ['split', 'group', 'n', 'standard_%', 'dcore_%', 'anat_%', 'rank_fusion_%', 'unet_%', 'anat+rank_fusion_%', 'rank_fusion_minus_anat_pp', 'rank_fusion_minus_anat_ci', 'rank_fusion_minus_dcore_pp']
    print(G[cols].round(2).to_string(index=False))
    print('\nDECISION RULE (plan v4):', json.dumps(dec, indent=1))
    return dec


# ---------------------------------------------------------------- run
T_ALL4 = time.time()
C4 = stageA()
DEC4 = stageB(C4)
(OUT4 / 'run_meta.json').write_text(json.dumps({
    'script': 'step11_plan_v4_coverage_v1.py', 'status': 'post hoc, exploratory', 'plan_sha256': PLAN_SHA4, 'source_run': SRC4.name,
    'n_patients': len(SUBJ4), 'bootstrap': {'n': N_BOOT4, 'seed': 0}, 'equivalence_margin_pp': MARGIN_PP,
    'env': {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__},
    'run_utc': datetime.now(timezone.utc).isoformat()}, indent=2))
(OUT4 / 'run_log.txt').write_text('\n'.join(LOG))
(OUT4 / 'DONE').write_text(datetime.now(timezone.utc).isoformat())
log(f'Plan v4 checks finished in {(time.time() - T_ALL4) / 60:.1f} min. Saved: {sorted(p.name for p in OUT4.iterdir())}')
