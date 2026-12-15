# step10_supervisor_checks_v1.py
# Post hoc reviewer checks (plan: Results/plans/analysis_plan_v3.md; every number is post hoc / exploratory).
# Six experiments in one resumable run, development (164) and locked test (71) patients kept separate:
#   1 anatomy-only baselines and "added value"      2 GliODIL degenerate-case sensitivity
#   3 pooled, per-centre and leave-one-centre-out   4 registration-noise robustness
#   5 volume saved at equal coverage                6 IDH-mutant exclusion
# Run with the fresh-session runner:
#   RUN_SCRIPT = 'step10_supervisor_checks_v1.py'
#   exec(open('/content/drive/MyDrive/Brain Tumor/Code/Step4_Pilot/step5_run_fresh_v2.py').read(), globals())
# Uses from the runner: DATA, ROOT, split, cohort_of, fail_of, load, sigmoid, topv, log, LOG, np, pd, Path, hashlib.
# Resumable: if the Colab runtime is lost, run the same cell again; finished stages are skipped
# (stage 1 rebuilds the local cache because a new runtime starts without it).
import json, time, os, re, warnings, shutil, pickle
import multiprocessing as mp
from datetime import datetime, timezone
import scipy, nibabel, sklearn
from scipy.ndimage import binary_fill_holes, distance_transform_edt, shift as nd_shift
from scipy.stats import rankdata, wilcoxon, chi2, f_oneway
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss

warnings.filterwarnings('ignore')
_OV = globals().get('RC_OVERRIDE', {})            # only used by the synthetic test harness
MIN_VOX, MIN_REC = _OV.get('MIN_VOX', 500), _OV.get('MIN_REC', 20)       # eligibility, as in Table 8 / steps 7-8
DOM_MM = _OV.get('DOM_MM', 30.0)                  # analysis domain: inside the tumour plus 30 mm around it
SAMPLE_N = _OV.get('SAMPLE_N', 20000)             # voxels sampled per development patient for the anatomy model
N_BOOT = _OV.get('N_BOOT', 4000)                  # bootstrap resamples, seed 0
N_DRAWS = _OV.get('N_DRAWS', 20)                  # registration-noise draws per patient and offset size
N_WORKERS = _OV.get('N_WORKERS', 2)
CV_SEED = 2026
C_GRID = _OV.get('C_GRID', [0.01, 0.1, 1.0, 10.0])
GLIODIL_DEGEN = _OV.get('GLIODIL_DEGEN', ['tum_gbm_083', 'tum_gbm_103'])
IDH_TCIA_NUMBERS = _OV.get('IDH_TCIA_NUMBERS', [1, 23, 35, 37])   # RHUH-0001, -0023, -0035, -0037: 'mut' in clinical_data_TCIA_RHUH-GBM.csv
IDH_MUTANT = _OV.get('IDH_MUTANT', None)          # optional explicit list of subject IDs; None = map from the TCIA numbers
PLAN_FILE = ROOT / 'Results' / 'plans' / 'analysis_plan_v3.md'
assert PLAN_FILE.is_file(), 'analysis_plan_v3.md not found in Results/plans - stop and report.'
PLAN_SHA = hashlib.sha256(PLAN_FILE.read_bytes()).hexdigest()

RCROOT = ROOT / 'Results' / 'supervisor_checks'; RCROOT.mkdir(parents=True, exist_ok=True)
_runs = sorted(p for p in RCROOT.glob('sc_*') if p.is_dir())
if _runs and not (_runs[-1] / 'DONE').exists() and not _OV.get('NEW_RUN'):
    OUT = _runs[-1]; log(f'Resuming unfinished run {OUT.name}')
else:
    OUT = RCROOT / f'sc_{datetime.now().strftime("%Y%m%d_%H%M%S")}'; OUT.mkdir(parents=True)
    log(f'New run {OUT.name}')
if (OUT / 'plan_sha256.txt').exists():
    assert (OUT / 'plan_sha256.txt').read_text().strip() == PLAN_SHA, 'Plan file changed since this run started - stop and report.'
(OUT / 'plan_sha256.txt').write_text(PLAN_SHA)
CACHE = Path(_OV.get('CACHE', '/content/sc_cache')); CACHE.mkdir(parents=True, exist_ok=True)
log(f'Outputs -> {OUT}\nAnalysis plan v3 sha256: {PLAN_SHA}\nsklearn {sklearn.__version__}, scipy {scipy.__version__}')
assert shutil.disk_usage(str(CACHE)).free / 1024 ** 3 > _OV.get('MIN_FREE_GB', 15), 'Need more than 15 GB free for the cache.'

SUBJ = sorted(split['subject'])
SPLIT_OF = dict(zip(split['subject'], split['split']))
DEVL = [s for s in SUBJ if SPLIT_OF[s] == 'dev']
TESTL = [s for s in SUBJ if SPLIT_OF[s] == 'test']
CENTRES = ['TUM', 'LUMIERE', 'RHUH']
RECDEF = {'enh': [3], 'enh_nec': [1, 3], 'full': [1, 2, 3]}
MODELS = ['unet', 'sbtc', 'gliodil', 'pinngbm']
GROWTH = ['sbtc', 'gliodil', 'pinngbm']
PLAN_NAMES = ['standard', 'unet_published', 'unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion']
BINS = [('0-5', -1.0, 5.0), ('5-15', 5.0, 15.0), ('15-30', 15.0, 30.0), ('>30', 30.0, 1e9)]
MIN_BIN_VOX = _OV.get('MIN_BIN_VOX', 50)
SHELLS_OUT = [('0-5', 0.0, 5.0), ('5-10', 5.0, 10.0), ('10-15', 10.0, 15.0), ('15-20', 15.0, 20.0), ('20-30', 20.0, 30.0)]
SHELLS_ALL = [('inside', -1.0, 0.0)] + SHELLS_OUT
FRACS = [round(0.50 + 0.01 * i, 2) for i in range(71)]            # 0.50 ... 1.20 in steps of 0.01
SC_MODEL = ['unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion', 'k']
SC_REF = ['dist', 'dcore', 'denh', 'signed', 'nlabel', 'csf', 'gm', 'wm']
SC_ANAT = ['anat', 'anat_nl', 'anat_loco'] + [f'anat+{m}' for m in SC_MODEL]
SC_ALL = SC_MODEL + SC_REF + SC_ANAT
SC4 = ['unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion', 'k', 'dist', 'wm', 'anat']   # scores in the registration-noise experiment
NICE = {'unet': 'U-Net', 'sbtc': 'LOTI', 'gliodil': 'GliODIL', 'pinngbm': 'PINN-GBM', 'rank_fusion': 'Rank fusion', 'k': 'Consensus k'}


def pct_rank(x):
    return rankdata(x, method='average') / x.size


def top_sel(score, V):
    idx, tie = topv(score, V)
    sel = np.zeros(score.size, bool); sel[idx] = True
    return sel, tie


def boot_ci(v, n=None, seed=0):
    n = n or N_BOOT
    v = np.asarray(v, float)
    if v.size == 0:
        return np.nan, np.nan
    rr = np.random.default_rng(seed)
    m = v[rr.integers(0, v.size, (n, v.size))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(p):
    p = np.asarray(p, float); out = np.full(p.shape, np.nan); ok = ~np.isnan(p); q = p[ok]
    order = np.argsort(q); adj = np.empty_like(q); run = 0.0
    for rank, j in enumerate(order):
        run = max(run, (len(q) - rank) * q[j]); adj[j] = min(run, 1.0)
    out[ok] = adj
    return out


def wil(a, b=None):
    d = np.asarray(a, float) if b is None else np.asarray(a, float) - np.asarray(b, float)
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


# ============================================================ stage 1: per-patient pass (geometry, plans, coverage, cache)
def _rows(common, tg, dw, plans, kk, y):
    """One coverage row, distance-bin rows, consensus rows and shell x k density rows (same definitions as steps 6 and 7)."""
    r = dict(common)
    for k_, t in tg.items():
        n = int(t.sum()); r[f'n_{k_}'] = n
        for p, sel in plans.items():
            r[f'{p}|{k_}'] = (t & sel).sum() / n if (n and sel is not None) else np.nan
    n = int(y.sum())
    binrows, consrows, densrows = [], [], []
    for name, a_, c_ in BINS:
        inbin = y & (dw > a_) & (dw <= c_); nb = int(inbin.sum())
        br = {'subject': common['subject'], 'split': common['split'], 'failure': common['failure'], 'bin': name, 'n_vox': nb}
        for p, sel in plans.items():
            br[p] = (inbin & sel).sum() / nb if (nb and sel is not None) else np.nan
        binrows.append(br)
    for kv in range(5):
        m_ = kk == kv
        consrows.append({'subject': common['subject'], 'split': common['split'], 'k': kv, 'vox': int(m_.sum()),
                         'enh_in_k': int((y & m_).sum()), 'enh_total': n})
    for name, a_, c_ in SHELLS_ALL:
        m_ = (dw > a_) & (dw <= c_) if name != 'inside' else (dw == 0)
        for kv in range(5):
            mk = m_ & (kk == kv)
            densrows.append({'subject': common['subject'], 'split': common['split'], 'cohort': common['cohort'],
                             'shell': name, 'k': kv, 'vox': int(mk.sum()), 'rec': int((y & mk).sum())})
    return r, binrows, consrows, densrows


def patient_pass(s):
    d = DATA / s
    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    shape = brain.shape
    bf = binary_fill_holes(brain); b = np.flatnonzero(bf)
    inb = brain.ravel()[b]
    rec = np.rint(load(d / 'recurrence_preop.nii.gz')).ravel()[b]
    tg = {k: np.isin(rec, v) & inb for k, v in RECDEF.items()}
    y = tg['enh']
    seg = np.rint(load(d / 'tumor_seg.nii.gz'))
    tum = np.isin(seg, [1, 2, 3]); assert tum.any(), f'{s}: empty tumour'
    core = np.isin(seg, [1, 3]); enh_m = seg == 3
    fb = []
    if not core.any(): core = tum; fb.append('core->tumour')
    if not enh_m.any(): enh_m = core; fb.append('enhancing->core')
    union = bf | tum
    lo_ = np.maximum(np.argwhere(union).min(0) - 2, 0); hi_ = np.minimum(np.argwhere(union).max(0) + 3, shape)
    sl = tuple(slice(a, c) for a, c in zip(lo_, hi_))
    loc = tuple(x - q.start for x, q in zip(np.unravel_index(b, shape), sl))
    tum_c = tum[sl]
    d_out, ind = distance_transform_edt(~tum_c, return_indices=True)
    d_in = distance_transform_edt(tum_c)
    nl_c = seg[sl][ind[0], ind[1], ind[2]]
    dw = d_out[loc]                                         # distance to the whole pre-operative tumour (0 inside), as in steps 6-8
    sg = np.where(tum_c, -d_in, d_out)[loc]                 # signed distance (negative inside)
    dc = distance_transform_edt(~core[sl])[loc]             # distance to the tumour core (labels 1 and 3)
    de = distance_transform_edt(~enh_m[sl])[loc]            # distance to enhancing tumour (label 3)
    nl = np.rint(nl_c[loc]).astype(np.int8)                 # label of the nearest tumour voxel
    tis = {}
    for key in ('csf', 'gm', 'wm'):
        f = d / f'{key}_pbmap.nii.gz'
        assert f.is_file(), f'{s}: {f.name} missing; found {[p.name for p in d.glob("*_pbmap.nii.gz")]}'
        tis[key] = load(f).ravel()[b].astype(np.float32)
    std = load(d / 'standard_plan.nii.gz') > 0
    V = int(std.sum()); assert V > 0
    plans = {'standard': std.ravel()[b], 'unet_published': (load(d / 'unet_plan.nii.gz') > 0).ravel()[b]}
    score = {'unet': sigmoid(load(d / 'unet_pred.nii.gz').ravel()[b])}
    for m in GROWTH:
        a = load(d / f'{m}_pred.nii.gz'); assert a.shape == shape, f'{s}: {m}_pred off-grid'
        score[m] = a.astype(np.float64).ravel()[b]
    pr = {m: pct_rank(score[m]) for m in MODELS}
    fusion = np.mean([pr[m] for m in MODELS], axis=0)
    ties = {}
    for m in MODELS:
        plans[m], ties[m] = top_sel(score[m], V)
    plans['rank_fusion'], ties['rank_fusion'] = top_sel(fusion, V)
    kk = np.sum([plans[m] for m in MODELS], axis=0).astype(np.int8)
    common = {'subject': s, 'split': SPLIT_OF[s], 'cohort': cohort_of[s], 'failure': bool(fail_of[s]), 'V': V,
              'tie_unet': ties['unet'], 'tie_fusion': ties['rank_fusion']}
    r, binrows, consrows, densrows = _rows(common, tg, dw, plans, kk, y)
    n = int(y.sum())
    for m, sc in (('rank_fusion', fusion), ('unet', score['unet'])):          # volume curve, nested plans from one stable sort
        cum = np.cumsum(y[np.argsort(-sc, kind='stable')])
        for fr in FRACS:
            Vf = max(1, int(round(fr * V)))
            r[f'vc|{m}|{fr:.2f}'] = cum[Vf - 1] / n if n else np.nan
    out = {'subject': s, 'row': r, 'bins': binrows, 'cons': consrows, 'dens': densrows, 'fallback': ';'.join(fb), 'alt': None}
    dom = dw <= DOM_MM
    arrs = dict(dom_flat=b[dom].astype(np.int32), shape=np.array(shape), y=y[dom], inb=inb[dom], dw=dw[dom].astype(np.float64),
                sg=sg[dom].astype(np.float32), dc=dc[dom].astype(np.float32), de=de[dom].astype(np.float32), nl=nl[dom],
                csf=tis['csf'][dom], gm=tis['gm'][dom], wm=tis['wm'][dom],
                pr_unet=pr['unet'][dom], pr_sbtc=pr['sbtc'][dom], pr_gliodil=pr['gliodil'][dom], pr_pinngbm=pr['pinngbm'][dom],
                fusion=fusion[dom], k=kk[dom], rec_flat=b[y].astype(np.int32))
    if s in GLIODIL_DEGEN:                                    # experiment 2: rank fusion and k from the three remaining models
        m3 = [m for m in MODELS if m != 'gliodil']
        fusion3 = np.mean([pr[m] for m in m3], axis=0)
        plans3 = dict(plans); plans3['gliodil'] = None
        plans3['rank_fusion'], _ = top_sel(fusion3, V)
        k3 = np.sum([plans[m] for m in m3], axis=0).astype(np.int8)
        k3 = np.where(k3 == 3, 4, k3).astype(np.int8)        # agreement of all available models counts as the top level
        ra, ba, ca, da = _rows(common, tg, dw, plans3, k3, y)
        out['alt'] = {'row': ra, 'bins': ba, 'cons': ca, 'dens': da}
        arrs['fusion_alt'] = fusion3[dom]; arrs['k_alt'] = k3[dom]
    np.savez(CACHE / f'{s}.npz', **arrs)
    return out


def stage1():
    f_cov = OUT / 'pp_coverage.csv'
    if f_cov.exists() and all((CACHE / f'{s}.npz').exists() for s in SUBJ):
        log('Stage 1 already done (cache present) - skipped'); return
    t0 = time.time(); res = []
    if N_WORKERS > 1:
        with mp.get_context('fork').Pool(N_WORKERS) as pool:
            for i, o in enumerate(pool.imap(patient_pass, SUBJ, chunksize=1), 1):
                res.append(o)
                if i % 25 == 0: log(f'  stage 1: {i}/{len(SUBJ)} patients, {(time.time() - t0) / 60:.1f} min')
    else:
        for i, s in enumerate(SUBJ, 1):
            res.append(patient_pass(s))
            if i % 25 == 0: log(f'  stage 1: {i}/{len(SUBJ)} patients, {(time.time() - t0) / 60:.1f} min')
    pd.DataFrame([o['row'] for o in res]).to_csv(f_cov, index=False)
    pd.DataFrame([r for o in res for r in o['bins']]).to_csv(OUT / 'pp_bins.csv', index=False)
    pd.DataFrame([r for o in res for r in o['cons']]).to_csv(OUT / 'pp_cons.csv', index=False)
    pd.DataFrame([r for o in res for r in o['dens']]).to_csv(OUT / 'pp_dens.csv', index=False)
    alts = [o for o in res if o['alt']]
    pd.DataFrame([o['alt']['row'] for o in alts]).to_csv(OUT / 'pp_alt_coverage.csv', index=False)
    pd.DataFrame([r for o in alts for r in o['alt']['bins']]).to_csv(OUT / 'pp_alt_bins.csv', index=False)
    pd.DataFrame([r for o in alts for r in o['alt']['cons']]).to_csv(OUT / 'pp_alt_cons.csv', index=False)
    pd.DataFrame([r for o in alts for r in o['alt']['dens']]).to_csv(OUT / 'pp_alt_dens.csv', index=False)
    fbs = [(o['subject'], o['fallback']) for o in res if o['fallback']]
    log(f'Stage 1 done in {(time.time() - t0) / 60:.1f} min; distance fallbacks used: {fbs if fbs else "none"}')


# ============================================================ stage 2: anatomy-only models (experiment 1) - fitted on development voxels only
def feat_matrix(z, idx=None, nl_variant=False):
    g = (lambda k: z[k]) if idx is None else (lambda k: z[k][idx])
    sg, dc, de, nl = g('sg'), g('dc'), g('de'), g('nl')
    cols = [sg, dc, de, (nl == 2), (nl == 3), g('csf'), g('gm'), g('wm')]
    if nl_variant:                                           # sensitivity: simple non-linear terms of the distances
        cols += [np.log1p(np.clip(sg, 0, None)), np.log1p(dc), np.log1p(de), sg ** 2, dc ** 2, de ** 2]
    return np.column_stack(cols).astype(np.float32)


def fit_lr(X, yv, C):
    ver = tuple(int(x) for x in sklearn.__version__.split('.')[:2])
    solver = 'newton-cholesky' if ver >= (1, 2) else 'lbfgs'
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, solver=solver, max_iter=300))
    clf.fit(X, yv)
    return clf


def logit(clf, X, chunk=400000):
    return np.concatenate([clf.decision_function(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def stage2():
    f_meta = OUT / 'anat_meta.json'
    if f_meta.exists() and all((CACHE / f'{s}_scores.npz').exists() for s in SUBJ):
        log('Stage 2 already done - skipped'); return
    t0 = time.time()
    rng_f = np.random.default_rng(CV_SEED)
    perm = rng_f.permutation(len(DEVL))
    fold_of = {s: int(perm[i] % 5) for i, s in enumerate(DEVL)}            # patient-grouped 5-fold, seed 2026
    # --- training sample: SAMPLE_N random domain voxels per development patient
    Xs, Xn, ys, gs, fs, samp = [], [], [], [], [], {}
    for i, s in enumerate(DEVL):
        z = np.load(CACHE / f'{s}.npz'); N = len(z['y'])
        idx = np.sort(np.random.default_rng(CV_SEED + i).choice(N, min(N, SAMPLE_N), replace=False))
        samp[s] = idx
        Xs.append(feat_matrix(z, idx)); Xn.append(feat_matrix(z, idx, True)); ys.append(z['y'][idx])
        gs.append(np.full(idx.size, i)); fs.append(np.full(idx.size, fold_of[s]))
    X, XN, yv, grp, fol = np.vstack(Xs), np.vstack(Xn), np.concatenate(ys), np.concatenate(gs), np.concatenate(fs)
    del Xs, Xn
    log(f'Anatomy model: {len(yv):,} sampled development voxels, {int(yv.sum()):,} recurrence voxels ({100 * yv.mean():.2f}%)')
    # --- reference orientations and the nearest-label ordering, from development voxels only
    nlc = 1 + X[:, 3].astype(int) + 2 * X[:, 4].astype(int)
    lab_rate = {lab: float(yv[nlc == lab].mean()) if (nlc == lab).any() else 0.0 for lab in (1, 2, 3)}
    orient = {}
    for j, nm in ((5, 'csf'), (6, 'gm'), (7, 'wm')):
        orient[nm] = 1.0 if X[yv, j].mean() >= X[~yv, j].mean() else -1.0
    log(f'Reference ordering fitted on development voxels: nearest-label recurrence rates {lab_rate}; tissue orientation {orient}')
    # --- tune C by 5-fold patient-grouped cross-validation (log-loss), then keep the fold models of the best C
    res, models = [], {}
    for variant, XX in (('anat', X), ('anat_nl', XN)):
        best = None
        for C in C_GRID:
            oof = np.zeros(len(yv)); mm = []
            for f in range(5):
                tr, va = fol != f, fol == f
                clf = fit_lr(XX[tr], yv[tr], C); mm.append(clf)
                oof[va] = clf.predict_proba(XX[va])[:, 1]
            ll = log_loss(yv, np.clip(oof, 1e-9, 1 - 1e-9))
            res.append({'model': variant, 'C': C, 'cv_logloss': ll})
            log(f'  {variant}: C={C:g} 5-fold log-loss {ll:.5f} ({(time.time() - t0) / 60:.1f} min)')
            if best is None or ll < best[0]: best = (ll, C, mm)
        models[variant] = best
        models[variant + '_final'] = fit_lr(XX, yv, best[1])
    pd.DataFrame(res).to_csv(OUT / 'anat_cv.csv', index=False)
    coefs = []
    for variant in ('anat', 'anat_nl'):
        lr = models[variant + '_final'][-1]; sc = models[variant + '_final'][0]
        for j, c in enumerate(lr.coef_[0]):
            coefs.append({'model': variant, 'feature_index': j, 'coef_per_sd': float(c), 'mean': float(sc.mean_[j]), 'sd': float(sc.scale_[j])})
    pd.DataFrame(coefs).to_csv(OUT / 'anat_coef.csv', index=False)
    # --- out-of-fold logits for development patients, frozen-model logits for test patients
    S = {}
    for s in SUBJ:
        z = np.load(CACHE / f'{s}.npz'); d_ = {}
        for variant, nlv in (('anat', False), ('anat_nl', True)):
            Xp = feat_matrix(z, None, nlv)
            clf = models[variant][2][fold_of[s]] if s in fold_of else models[variant + '_final']
            d_[variant] = logit(clf, Xp)
        S[s] = d_
    # --- leave-one-centre-out anatomy model: trained on development patients of the other two centres
    for c in CENTRES:
        trn = np.concatenate([np.full(samp[s].size, cohort_of[s] != c) for s in DEVL])
        if trn.sum() == 0 or yv[trn].sum() == 0:
            continue
        clf = fit_lr(X[trn], yv[trn], models['anat'][1])
        for s in SUBJ:
            if cohort_of[s] == c:
                S[s]['anat_loco'] = logit(clf, feat_matrix(np.load(CACHE / f'{s}.npz')))
    # --- added value: anatomy logit + one model score, second-stage logistic regression, same folds
    pr_key = {'unet': 'pr_unet', 'sbtc': 'pr_sbtc', 'gliodil': 'pr_gliodil', 'pinngbm': 'pr_pinngbm', 'rank_fusion': 'fusion', 'k': 'k'}
    for m in SC_MODEL:
        Z2 = []
        for s in DEVL:
            z = np.load(CACHE / f'{s}.npz')
            Z2.append(np.column_stack([S[s]['anat'][samp[s]], z[pr_key[m]][samp[s]].astype(float)]))
        Z2 = np.vstack(Z2)
        fm = [fit_lr(Z2[fol != f], yv[fol != f], 1.0) for f in range(5)]
        fin = fit_lr(Z2, yv, 1.0)
        for s in SUBJ:
            z = np.load(CACHE / f'{s}.npz')
            clf = fm[fold_of[s]] if s in fold_of else fin
            S[s][f'anat+{m}'] = clf.decision_function(np.column_stack([S[s]['anat'], z[pr_key[m]].astype(float)]))
            if s in GLIODIL_DEGEN and m in ('gliodil', 'rank_fusion', 'k'):
                alt = {'rank_fusion': 'fusion_alt', 'k': 'k_alt'}.get(m)
                S[s][f'anat+{m}|alt'] = (np.full(len(z['y']), np.nan) if alt is None else
                                         clf.decision_function(np.column_stack([S[s]['anat'], z[alt].astype(float)])))
    for s in SUBJ:
        np.savez(CACHE / f'{s}_scores.npz', **S[s])
    (OUT / 'anat_meta.json').write_text(json.dumps({
        'cv_seed': CV_SEED, 'folds': 5, 'C_grid': C_GRID, 'best_C_anat': models['anat'][1], 'best_C_anat_nl': models['anat_nl'][1],
        'sample_per_patient': SAMPLE_N, 'n_voxels': int(len(yv)), 'n_recurrence_voxels': int(yv.sum()),
        'nearest_label_rate': lab_rate, 'tissue_orientation': orient, 'domain_mm': DOM_MM,
        'fold_of_patient': fold_of}, indent=2))
    log(f'Stage 2 done in {(time.time() - t0) / 60:.1f} min; best C: anat {models["anat"][1]}, anat_nl {models["anat_nl"][1]}')


# ============================================================ stage 3: AUC pass (experiments 1-4 raw material)
def _meta():
    m = json.loads((OUT / 'anat_meta.json').read_text())
    return {int(k): v for k, v in m['nearest_label_rate'].items()}, m['tissue_orientation']


def build_scores(z, zs, lab_rate, orient, alt=False):
    lab = np.array([0.0, lab_rate[1], lab_rate[2], lab_rate[3]])
    sc = {'unet': z['pr_unet'], 'sbtc': z['pr_sbtc'], 'gliodil': z['pr_gliodil'], 'pinngbm': z['pr_pinngbm'],
          'rank_fusion': z['fusion'], 'k': z['k'].astype(float),
          'dist': -z['dw'], 'dcore': -z['dc'].astype(float), 'denh': -z['de'].astype(float), 'signed': -z['sg'].astype(float),
          'nlabel': lab[z['nl']], 'csf': orient['csf'] * z['csf'].astype(float), 'gm': orient['gm'] * z['gm'].astype(float),
          'wm': orient['wm'] * z['wm'].astype(float)}
    for key in ('anat', 'anat_nl', 'anat_loco'):
        if key in zs.files: sc[key] = zs[key]
    for m in SC_MODEL:
        sc[f'anat+{m}'] = zs[f'anat+{m}']
    if alt:
        sc['gliodil'] = np.full(len(z['y']), np.nan)
        sc['rank_fusion'] = z['fusion_alt']; sc['k'] = z['k_alt'].astype(float)
        sc['anat+gliodil'] = zs['anat+gliodil|alt']; sc['anat+rank_fusion'] = zs['anat+rank_fusion|alt']; sc['anat+k'] = zs['anat+k|alt']
    return sc


def region_groups(dw):
    ring = np.ceil(dw).astype(int)
    groups = [('ring', str(r), np.flatnonzero(ring == r)) for r in range(1, 31)]
    for name, a_, c_ in SHELLS_OUT:
        groups.append(('shell', name, np.flatnonzero((dw > a_) & (dw <= c_))))
    groups.append(('inside', 'inside', np.flatnonzero(dw == 0)))
    return groups


def auc_rows(s, z, sc, score_names, with_ranks=False):
    y = z['y']; groups = region_groups(z['dw']); rows = []; rk_keep = {}
    for region, gname, idx in groups:
        yy = y[idx]; nv, nr = int(idx.size), int(yy.sum())
        ok = nv >= MIN_VOX and nr >= MIN_REC and nr < nv
        row = {'subject': s, 'split': SPLIT_OF[s], 'cohort': cohort_of[s], 'region': region, 'group': gname,
               'n_vox': nv, 'n_rec': nr, 'eligible': ok}
        need = ok or (with_ranks and region == 'ring' and nv >= MIN_VOX)
        rk = {}
        if need:
            for nm in score_names:
                v = sc[nm][idx]
                if np.isnan(v).any():
                    continue
                rk[nm] = rankdata(v)
        for nm in score_names:
            row[f'auc_{nm}'] = ((rk[nm][yy].sum() - nr * (nr + 1) / 2) / (nr * (nv - nr))) if (ok and nm in rk) else np.nan
        rows.append(row)
        if with_ranks and region == 'ring' and nv >= MIN_VOX:
            rk_keep[gname] = (idx, rk)
    return rows, rk_keep


def shifted_y(z, vec, box):
    lo, hi, base = box
    m = np.zeros(tuple(hi - lo), np.float32); m[tuple((base - lo[:, None]))] = 1.0
    sh = nd_shift(m, vec, order=1, mode='constant', cval=0.0, prefilter=False)
    nz = np.argwhere(sh > 0.5) + lo
    out = np.zeros(len(z['y']), bool)
    if nz.size:
        flat = np.ravel_multi_index(tuple(nz.T), tuple(int(x) for x in z['shape']))
        dom_flat = z['dom_flat']
        pos = np.searchsorted(dom_flat, flat); pos = np.minimum(pos, dom_flat.size - 1)
        hit = dom_flat[pos] == flat
        out[pos[hit]] = True
    return out & z['inb']


def auc_patient(pos_by_group, rk_keep, names):
    """patient-level recurrence-weighted mean AUC over eligible 1-mm rings, from stored ranks"""
    num = {n: 0.0 for n in names}; den = {n: 0.0 for n in names}; ne = 0
    for g, (idx, rk) in rk_keep.items():
        p = pos_by_group[g]; n1 = int(p.sum()); nv = idx.size
        if not (nv >= MIN_VOX and n1 >= MIN_REC and n1 < nv):
            continue
        ne += 1
        for n in names:
            if n in rk:
                a = (rk[n][p].sum() - n1 * (n1 + 1) / 2) / (n1 * (nv - n1))
                num[n] += a * n1; den[n] += n1
    return {n: (num[n] / den[n] if den[n] > 0 else np.nan) for n in names}, ne


def auc_pass(s):
    lab_rate, orient = _meta()
    z = np.load(CACHE / f'{s}.npz'); zs = np.load(CACHE / f'{s}_scores.npz')
    sc = build_scores(z, zs, lab_rate, orient)
    names = [n for n in SC_ALL if n in sc]
    rows, rk_keep = auc_rows(s, z, sc, names, with_ranks=True)
    alt_rows = None
    if s in GLIODIL_DEGEN:
        sca = build_scores(z, zs, lab_rate, orient, alt=True)
        alt_rows, _ = auc_rows(s, z, sca, [n for n in SC_ALL if n in sca])
    # experiment 4: registration noise (random 3-D shift of the enhancing-recurrence mask, ring AUC recomputed)
    rec_flat = z['rec_flat']; shp = tuple(int(x) for x in z['shape'])
    noise = []
    n4 = [n for n in SC4 if n in sc]
    y0 = z['y']
    pos0 = {g: y0[idx] for g, (idx, rk) in rk_keep.items()}
    a0, ne0 = auc_patient(pos0, rk_keep, n4)
    for n in n4:
        noise.append({'subject': s, 'split': SPLIT_OF[s], 'cohort': cohort_of[s], 'mag': 0.0, 'draw': 0, 'score': n,
                      'auc': a0[n], 'n_rings': ne0, 'vol_ratio': 1.0})
    if rec_flat.size:
        co = np.array(np.unravel_index(rec_flat.astype(np.int64), shp))
        lo = np.maximum(co.min(1) - 5, 0); hi = np.minimum(co.max(1) + 6, np.array(shp))
        box = (lo, hi, co)
        ss = sorted(SUBJ).index(s)
        for mag in (1.0, 2.0):
            rg = np.random.default_rng([CV_SEED, int(mag), ss])
            for dr in range(1, N_DRAWS + 1):
                v = rg.normal(size=3); v = mag * v / np.linalg.norm(v)
                ys = shifted_y(z, v, box)
                pos = {g: ys[idx] for g, (idx, rk) in rk_keep.items()}
                a1, ne1 = auc_patient(pos, rk_keep, n4)
                vr = ys.sum() / max(1, y0.sum())
                for n in n4:
                    noise.append({'subject': s, 'split': SPLIT_OF[s], 'cohort': cohort_of[s], 'mag': mag, 'draw': dr, 'score': n,
                                  'auc': a1[n], 'n_rings': ne1, 'vol_ratio': vr})
    return rows, alt_rows, noise


def stage3():
    f = OUT / 'auc_long.csv'
    if f.exists() and (OUT / 'noise_long.csv').exists():
        log('Stage 3 already done - skipped'); return
    t0 = time.time(); R, RA, NZ = [], [], []
    if N_WORKERS > 1:
        with mp.get_context('fork').Pool(N_WORKERS) as pool:
            for i, (rows, alt, noise) in enumerate(pool.imap(auc_pass, SUBJ, chunksize=1), 1):
                R += rows; NZ += noise
                if alt: RA += alt
                if i % 25 == 0: log(f'  stage 3: {i}/{len(SUBJ)} patients, {(time.time() - t0) / 60:.1f} min')
    else:
        for i, s in enumerate(SUBJ, 1):
            rows, alt, noise = auc_pass(s); R += rows; NZ += noise
            if alt: RA += alt
            if i % 25 == 0: log(f'  stage 3: {i}/{len(SUBJ)} patients, {(time.time() - t0) / 60:.1f} min')
    pd.DataFrame(RA).to_csv(OUT / 'auc_long_alt.csv', index=False)
    pd.DataFrame(NZ).to_csv(OUT / 'noise_long.csv', index=False)
    pd.DataFrame(R).to_csv(f, index=False)
    log(f'Stage 3 done in {(time.time() - t0) / 60:.1f} min')


# ============================================================ stage 4: statistics and the six experiments
REFS1 = ['dist', 'dcore', 'denh', 'signed', 'nlabel', 'csf', 'gm', 'wm', 'anat', 'anat_nl']
REG_NICE = {'ring': '1-mm rings (1-30 mm)', 'shell': 'outside-tumour shells (0-30 mm)', 'inside': 'inside the tumour',
            'allshell': 'all shells incl. inside (plan v2 H4)'}


def patient_auc(AL, regions):
    q = AL[AL.region.isin(regions) & AL.eligible]
    out = {}
    for sc in SC_ALL:
        col = f'auc_{sc}'
        if col not in q: continue
        t = q.dropna(subset=[col])
        if t.empty: continue
        out[sc] = (t[col] * t['n_rec']).groupby(t['subject']).sum() / t['n_rec'].groupby(t['subject']).sum()
    return pd.DataFrame(out)


def pa_dict(AL):
    return {'ring': patient_auc(AL, ['ring']), 'shell': patient_auc(AL, ['shell']), 'inside': patient_auc(AL, ['inside']),
            'allshell': patient_auc(AL, ['shell', 'inside'])}


def split_mask(index, sp):
    return np.array([SPLIT_OF[i] == sp for i in index])


def pair_stats(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b)); dd = (a - b)[ok]
    if dd.size < 3:
        return {'n': int(dd.size), 'mean_a': np.nan, 'mean_b': np.nan, 'mean_diff': np.nan, 'ci_low': np.nan, 'ci_high': np.nan, 'p': np.nan}
    lo, hi = boot_ci(dd)
    return {'n': int(dd.size), 'mean_a': float(a[ok].mean()), 'mean_b': float(b[ok].mean()), 'mean_diff': float(dd.mean()),
            'ci_low': lo, 'ci_high': hi, 'p': wil(dd)}


def pairs_block(t, refs, label, extra):
    """model score minus reference, Holm over the six scores within each reference"""
    rows = []
    for ref in refs:
        if ref not in t: continue
        ps = [pair_stats(t[m].values if m in t else np.full(len(t), np.nan), t[ref].values) for m in SC_MODEL]
        adj = holm([x['p'] for x in ps])
        for m, x, a in zip(SC_MODEL, ps, adj):
            rows.append({**extra, 'score': m, 'reference': ref, **x, 'p_holm': a})
    return rows


def exp1(PA):
    S_rows, P_rows, A_rows = [], [], []
    for region in ('ring', 'shell', 'inside'):
        for sp in ('dev', 'test'):
            t = PA[region][split_mask(PA[region].index, sp)]
            for sc in SC_ALL:
                if sc not in t: continue
                v = t[sc].dropna().values
                if v.size:
                    lo, hi = boot_ci(v)
                    S_rows.append({'region': region, 'split': sp, 'score': sc, 'n': int(v.size), 'mean_auc': v.mean(), 'ci_low': lo, 'ci_high': hi})
            P_rows += pairs_block(t, REFS1, '', {'region': region, 'split': sp})
            ps = [pair_stats(t[f'anat+{m}'].values, t['anat'].values) for m in SC_MODEL if f'anat+{m}' in t and 'anat' in t]
            if ps:
                adj = holm([x['p'] for x in ps])
                for m, x, a in zip(SC_MODEL, ps, adj):
                    A_rows.append({'region': region, 'split': sp, 'score': m, **x, 'p_holm': a})
    S, P, A = pd.DataFrame(S_rows), pd.DataFrame(P_rows), pd.DataFrame(A_rows)
    # pre-specified decision rule (plan v3): test set, 1-mm rings
    pt = P[(P.region == 'ring') & (P.split == 'test')]
    def passed(m, ref):
        r = pt[(pt.score == m) & (pt.reference == ref)]
        return bool(len(r) and r.iloc[0].ci_low > 0 and r.iloc[0].p_holm < 0.05)
    five = ['unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion']
    L2 = all(passed(m, ref) for m in five for ref in ['dist', 'dcore', 'denh', 'signed', 'wm'])
    L3 = passed('rank_fusion', 'anat')
    av = A[(A.region == 'ring') & (A.split == 'test') & (A.score == 'rank_fusion')]
    added = bool(len(av) and av.iloc[0].ci_low > 0 and av.iloc[0].p_holm < 0.05)
    dec = {'rule': 'test set, 1-mm rings; success = lower 95% bootstrap CI of the paired AUC difference > 0 and Holm p < 0.05 over the six scores',
           'level2_beyond_distance_and_tissue_references': L2,
           'level3_rank_fusion_beyond_anatomy_only': L3,
           'single_models_beyond_anatomy_only': {m: passed(m, 'anat') for m in five},
           'added_value_fusion_over_anatomy_only': added,
           'wording': ('beyond anatomy' if L3 else ('beyond distance and tissue references, not shown beyond a multi-feature anatomy model' if L2
                                                      else 'only the weaker statement allowed (see tables)'))}
    return S, P, A, dec


def exp3(PA):
    sc_rows, pr_rows = [], []
    def subset(T, which):
        idx = [i for i in T.index if (which == 'pooled' or (which.startswith('without_') and cohort_of[i] != which[8:])
                                       or cohort_of[i] == which)]
        return T.loc[idx]
    for which in ['pooled'] + CENTRES + [f'without_{c}' for c in CENTRES]:
        for region in ('ring', 'shell', 'inside') if which == 'pooled' else ('ring', 'inside'):
            t = subset(PA[region], which)
            if which == 'pooled':
                for sc in SC_MODEL + ['dist', 'wm', 'anat']:
                    if sc in t:
                        v = t[sc].dropna().values
                        if v.size:
                            lo, hi = boot_ci(v)
                            sc_rows.append({'subset': which, 'region': region, 'score': sc, 'n': int(v.size), 'mean_auc': v.mean(), 'ci_low': lo, 'ci_high': hi})
            refs = ['dist', 'wm', 'anat'] if which == 'pooled' else (['dist', 'wm', 'anat_loco'] if which in CENTRES else ['dist', 'wm'])
            pr_rows += pairs_block(t, refs, '', {'subset': which, 'region': region})
    interaction = []
    for region in ('ring', 'inside'):
        for m in SC_MODEL:
            for ref in ('dist', 'wm'):
                d = (PA[region][m] - PA[region][ref]).dropna()
                cen = np.array([cohort_of[i] for i in d.index])
                gr = [d.values[cen == c] for c in CENTRES if (cen == c).sum() > 1]
                F, pF = f_oneway(*gr) if len(gr) > 1 else (np.nan, np.nan)
                row = {'region': region, 'score': m, 'reference': ref, 'n': int(d.size), 'F_centre_effect': F, 'p_F': pF,
                       'tau2_centre': np.nan, 'p_lrt_tau2': np.nan}
                try:
                    import statsmodels.formula.api as smf, statsmodels.api as sm
                    df = pd.DataFrame({'d': d.values, 'centre': cen})
                    ml = smf.mixedlm('d ~ 1', df, groups=df['centre']).fit(reml=False)
                    ll0 = sm.OLS(df['d'], np.ones(len(df))).fit().llf
                    row['tau2_centre'] = float(ml.cov_re.iloc[0, 0]); row['p_lrt_tau2'] = float(0.5 * chi2.sf(max(2 * (ml.llf - ll0), 0), 1))
                except Exception as e:
                    row['mixed_note'] = str(e)[:80]
                interaction.append(row)
    return pd.DataFrame(sc_rows), pd.DataFrame(pr_rows), pd.DataFrame(interaction)


def exp4(NZ):
    rows = []
    names = ['unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion', 'k']
    for sp in ('dev', 'test'):
        for mag in (0.0, 1.0, 2.0):
            draws = [0] if mag == 0 else range(1, N_DRAWS + 1)
            for dr in draws:
                q = NZ[(NZ.split == sp) & (NZ.mag == mag) & (NZ.draw == dr)]
                W = q.pivot_table(index='subject', columns='score', values='auc')
                if 'dist' not in W: continue
                ps = [pair_stats(W[m].values, W['dist'].values) if m in W else {'p': np.nan, 'mean_diff': np.nan, 'mean_a': np.nan, 'mean_b': np.nan, 'n': 0} for m in names]
                adj = holm([x['p'] for x in ps])
                vr = q.drop_duplicates('subject')['vol_ratio'].mean()
                for m, x, a in zip(names, ps, adj):
                    rows.append({'split': sp, 'mag_mm': mag, 'draw': dr, 'score': m, 'n': x['n'], 'mean_auc': x['mean_a'], 'mean_dist_auc': x['mean_b'],
                                 'diff_vs_dist': x['mean_diff'], 'p': x['p'], 'p_holm': a, 'mean_vol_ratio': vr})
    D = pd.DataFrame(rows)
    sm_rows = []
    for (sp, mag, m), g in D.groupby(['split', 'mag_mm', 'score']):
        sm_rows.append({'split': sp, 'mag_mm': mag, 'score': m, 'draws': len(g), 'mean_auc': g.mean_auc.mean(), 'min_auc': g.mean_auc.min(),
                        'max_auc': g.mean_auc.max(), 'mean_dist_auc': g.mean_dist_auc.mean(), 'mean_diff': g.diff_vs_dist.mean(),
                        'min_diff': g.diff_vs_dist.min(), 'max_diff': g.diff_vs_dist.max(),
                        'share_draws_diff_gt0': float((g.diff_vs_dist > 0).mean()),
                        'share_draws_holm_sig': float(((g.diff_vs_dist > 0) & (g.p_holm < 0.05)).mean()),
                        'mean_vol_ratio': g.mean_vol_ratio.mean()})
    return D, pd.DataFrame(sm_rows)


def exp5(T):
    rows = []
    for sp in ('dev', 'test'):
        t = T[T.split == sp]
        F = t[[f'vc|rank_fusion|{fr:.2f}' for fr in FRACS]].values
        U = t[[f'vc|unet|{fr:.2f}' for fr in FRACS]].values
        std = t['standard|enh'].values
        ok = ~(np.isnan(F).any(1) | np.isnan(U).any(1) | np.isnan(std))
        F, U, std = F[ok], U[ok], std[ok]; n = len(std)
        for nm, M in (('rank_fusion', F), ('unet', U)):
            mean_c = M.mean(0); target = std.mean()
            hit = np.flatnonzero(mean_c >= target)
            point = FRACS[hit[0]] if hit.size else np.nan
            rg = np.random.default_rng(0); cross = []
            for c0 in range(0, N_BOOT, 500):
                m_ = min(500, N_BOOT - c0)
                idx = rg.integers(0, n, (m_, n))
                mc = M[idx].mean(1); ms = std[idx].mean(1)
                okk = mc >= ms[:, None]
                first = np.where(okk.any(1), okk.argmax(1), -1)
                cross += [FRACS[j] if j >= 0 else np.nan for j in first]
            cross = np.array(cross, float)
            rows.append({'split': sp, 'plan': nm, 'n': n, 'standard_mean_cov_%': 100 * target, 'cov_at_1.00V_%': 100 * mean_c[FRACS.index(1.0)],
                         'crossing_volume_fraction': point, 'volume_saved_%': 100 * (1 - point) if point == point else np.nan,
                         'ci_low_fraction': np.nanpercentile(cross, 2.5) if np.isfinite(cross).any() else np.nan,
                         'ci_high_fraction': np.nanpercentile(cross, 97.5) if np.isfinite(cross).any() else np.nan,
                         'share_resamples_reaching': float(np.isfinite(cross).mean())})
    return pd.DataFrame(rows)


def paired_cov(a, ref, label, sp):
    ok = ~(np.isnan(a) | np.isnan(ref)); a, ref = np.asarray(a)[ok], np.asarray(ref)[ok]
    dd = 100 * (a - ref); lo, hi = boot_ci(dd)
    return {'split': sp, 'test': label, 'n': int(ok.sum()), 'mean_a_%': 100 * a.mean(), 'mean_ref_%': 100 * ref.mean(), 'diff_pp': dd.mean(),
            'ci_low': lo, 'ci_high': hi, 'pct_a_better': 100 * (dd > 0).mean(), 'p': wilcoxon(a, ref).pvalue if np.any(dd != 0) else 1.0}


def agg_main(T, B, C, PAx):
    """Tables 5, 7, 8, 9 and the consensus results (same definitions as steps 6-8), from per-patient tables."""
    out = {}
    summ = []
    for sp in ('dev', 'test'):
        t = T[T.split == sp]
        for grp, mask in [('all', np.ones(len(t), bool)), ('failure', t.failure.values.astype(bool)), ('non-failure', ~t.failure.values.astype(bool))] + \
                         [(c, (t.cohort == c).values) for c in CENTRES]:
            for k in RECDEF:
                row = {'split': sp, 'group': grp, 'target': k, 'n': int(mask.sum())}
                for p in PLAN_NAMES:
                    row[p] = 100 * t.loc[mask, f'{p}|{k}'].mean()
                if k == 'enh':
                    row['oracle'] = 100 * t.loc[mask, [f'{p}|enh' for p in PLAN_NAMES]].max(axis=1).mean()
                summ.append(row)
    out['cov_summary'] = pd.DataFrame(summ)
    hyp = []
    for sp in ('dev', 'test'):
        t = T[T.split == sp]
        hyp.append(paired_cov(t['rank_fusion|enh'].values, t['unet|enh'].values, 'H1 rank_fusion vs unet', sp))
        hyp.append(paired_cov(t['rank_fusion|enh'].values, t['unet_published|enh'].values, 'H2 rank_fusion vs unet_published', sp))
        bb = B[(B.split == sp) & (B.n_vox >= MIN_BIN_VOX)].copy()
        bb['growth_mean'] = bb[GROWTH].mean(axis=1)
        for lab, binname, a, ref in [('H3a 15-30 unet vs growth', '15-30', 'unet', 'growth_mean'),
                                     ('H3b >30 unet vs growth', '>30', 'unet', 'growth_mean'),
                                     ('H3c 0-5 growth vs unet', '0-5', 'growth_mean', 'unet')]:
            q = bb[bb.bin == binname]
            hyp.append(paired_cov(q[a].values, q[ref].values, lab, sp) if len(q) > 5 else {'split': sp, 'test': lab, 'n': len(q), 'p': np.nan})
    H = pd.DataFrame(hyp)
    for sp in ('dev', 'test'):
        m = (H.split == sp) & H['p'].notna()
        H.loc[m, 'p_holm'] = holm(H.loc[m, 'p'].values)
    v = PAx['allshell']
    for sp in ('dev', 'test'):
        x = v.loc[split_mask(v.index, sp), 'k'].dropna().values
        lo, hi = boot_ci(x)
        H = pd.concat([H, pd.DataFrame([{'split': sp, 'test': 'H4 consensus k, distance-controlled', 'n': int(x.size), 'mean_a_%': x.mean(),
                                         'ci_low': lo, 'ci_high': hi, 'pct_a_better': 100 * (x > 0.5).mean(),
                                         'p': wil(x - 0.5)}])], ignore_index=True)
    out['hyp'] = H
    rows = []
    for region in ('ring', 'shell', 'inside'):
        for sp in ('dev', 'test'):
            t = PAx[region][split_mask(PAx[region].index, sp)]
            for sc in ['dist', 'wm', 'k', 'unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion']:
                if sc in t: rows.append({'region': region, 'split': sp, 'score': sc, 'n': int(t[sc].notna().sum()), 'mean_auc': t[sc].mean()})
    out['t8'] = pd.DataFrame(rows)
    cs = C.groupby(['split', 'k'])[['vox', 'enh_in_k']].sum()
    cs['share_volume_%'] = 100 * cs['vox'] / cs.groupby(level=0)['vox'].transform('sum')
    cs['share_enh_%'] = 100 * cs['enh_in_k'] / cs.groupby(level=0)['enh_in_k'].transform('sum')
    cs['density_per_1000'] = 1000 * cs['enh_in_k'] / cs['vox'].clip(lower=1)
    cs = cs.reset_index()
    pp = C[C.enh_total > 0].copy(); pp['share'] = pp.enh_in_k / pp.enh_total; pp['dens'] = pp.enh_in_k / pp.vox.clip(lower=1)
    extra = []
    for sp in ('dev', 'test'):
        q = pp[pp.split == sp]
        w4 = q[q.k == 4].set_index('subject'); w0 = q[q.k == 0].set_index('subject')
        both = w4.index.intersection(w0.index)
        extra.append({'split': sp, 'k': 4, 'per_patient_mean_share_%': 100 * w4['share'].mean(),
                      'pct_patients_density_k4_gt_k0': 100 * (w4.loc[both, 'dens'] > w0.loc[both, 'dens']).mean()})
    out['cons'] = cs.merge(pd.DataFrame(extra), on=['split', 'k'], how='left')
    return out


def compare(a, b, keys):
    m = a.merge(b, on=keys, how='outer', suffixes=('_base', '_new'))
    for c in [c[:-5] for c in m.columns if c.endswith('_base') and c[:-5] + '_new' in m.columns]:
        if pd.api.types.is_numeric_dtype(m[c + '_base']) and m[c + '_base'].dtype != bool:
            m[c + '_change'] = m[c + '_new'] - m[c + '_base']
    return m


KEYS = {'cov_summary': ['split', 'group', 'target'], 'hyp': ['split', 'test'], 't8': ['region', 'split', 'score'], 'cons': ['split', 'k']}


def variant_nogliodil(T, B, C, AL):
    alt = {n: pd.read_csv(OUT / f'pp_alt_{n}.csv') for n in ('coverage', 'bins', 'cons', 'dens')}
    ids = alt['coverage']['subject'].tolist()
    T2 = T.copy(); at = alt['coverage'].set_index('subject'); cols = [c for c in at.columns if c in T2.columns]
    T2.loc[ids, cols] = at.loc[ids, cols]
    B2 = pd.concat([B[~B.subject.isin(ids)], alt['bins']], ignore_index=True)
    C2 = pd.concat([C[~C.subject.isin(ids)], alt['cons']], ignore_index=True)
    ALa = pd.read_csv(OUT / 'auc_long_alt.csv')
    AL2 = pd.concat([AL[~AL.subject.isin(ids)], ALa], ignore_index=True)
    return T2, B2, C2, AL2, ids


def resolve_idh():
    if IDH_MUTANT:
        return list(IDH_MUTANT)
    rh = [s for s in SUBJ if cohort_of[s] == 'RHUH']
    num = {}
    for s in rh:
        d = re.findall(r'\d+', s)
        if d: num[int(d[-1])] = s
    ids = [num[n] for n in IDH_TCIA_NUMBERS if n in num]
    log(f'RHUH subjects in the analysis: {len(rh)}; mapped IDH-mutant numbers {IDH_TCIA_NUMBERS} to {ids}')
    return ids


def consistency_checks(T, AL, PA):
    try:
        fe_runs = sorted(p for p in (ROOT / 'Results' / 'final_eval').glob('final_*') if (p / 'per_subject.csv').exists())
        if fe_runs:
            FE = pd.read_csv(fe_runs[-1] / 'per_subject.csv').set_index('subject')
            for p in PLAN_NAMES:
                log(f'check vs {fe_runs[-1].name}: {p} enh coverage max |diff| = {(T[f"{p}|enh"] - FE.loc[T.index, f"{p}|enh"]).abs().max():.2e}')
            for m in ('rank_fusion', 'unet'):
                log(f'check: volume curve at 1.00 vs plan-v1 curve ({m}) max |diff| = {(T[f"vc|{m}|1.00"] - FE.loc[T.index, f"vc|{m}|1.00"]).abs().max():.2e}')
        au = sorted(p for p in (ROOT / 'Results' / 'audit_checks').glob('audit_*') if (p / 'ring_auc_all_scores_long.csv').exists())
        if au:
            R8 = pd.read_csv(au[-1] / 'ring_auc_all_scores_long.csv')
            mine = AL[AL.region == 'ring'].copy(); mine['ring_mm'] = mine['group'].astype(int)
            mm = R8.merge(mine, on=['subject', 'ring_mm'], suffixes=('_s8', ''))
            for a8, mi in (('unet', 'unet'), ('sbtc', 'sbtc'), ('gliodil', 'gliodil'), ('pinngbm', 'pinngbm'), ('rank_fusion', 'rank_fusion'), ('k', 'k'), ('negdist', 'dist')):
                log(f'check vs {au[-1].name}: ring AUC {mi} max |diff| = {(mm[f"auc_{a8}_s8"] - mm[f"auc_{mi}"]).abs().max():.2e} over {len(mm)} patient-rings')
        ref = {('ring', 'dev', 'dist'): .517, ('ring', 'test', 'dist'): .524, ('ring', 'dev', 'wm'): .555, ('ring', 'test', 'wm'): .518,
               ('ring', 'dev', 'k'): .604, ('ring', 'test', 'k'): .589, ('ring', 'dev', 'unet'): .657, ('ring', 'test', 'unet'): .647}
        for (rg, sp, sc), val in ref.items():
            t = PA[rg][split_mask(PA[rg].index, sp)]
            log(f'check vs paper Table 8: {rg} {sp} {sc}: mine {t[sc].mean():.3f}, paper {val:.3f}')
    except Exception as e:
        log(f'(consistency checks skipped: {e})')


def stage4():
    t0 = time.time()
    T = pd.read_csv(OUT / 'pp_coverage.csv').set_index('subject')
    B = pd.read_csv(OUT / 'pp_bins.csv'); C = pd.read_csv(OUT / 'pp_cons.csv'); AL = pd.read_csv(OUT / 'auc_long.csv')
    NZ = pd.read_csv(OUT / 'noise_long.csv')
    for df in (T,): df['failure'] = df['failure'].astype(bool)
    B['failure'] = B['failure'].astype(bool)
    PA = pa_dict(AL)
    consistency_checks(T, AL, PA)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    # ---- experiment 1
    S1, P1, A1, dec = exp1(PA)
    S1.to_csv(OUT / 'exp1_scores.csv', index=False); P1.to_csv(OUT / 'exp1_pairs.csv', index=False); A1.to_csv(OUT / 'exp1_added_value.csv', index=False)
    (OUT / 'exp1_decision.json').write_text(json.dumps(dec, indent=2))
    print('\n=== EXPERIMENT 1: mean AUC, 1-mm rings (post hoc) ===')
    print(S1[S1.region == 'ring'].pivot(index='score', columns='split', values='mean_auc').reindex(SC_ALL).dropna(how='all').round(3).to_string())
    print('\n--- test set, 1-mm rings: model score minus reference (mean diff [95% CI], Holm p) ---')
    q = P1[(P1.region == 'ring') & (P1.split == 'test') & P1.reference.isin(['dist', 'wm', 'signed', 'denh', 'anat'])].copy()
    q['diff'] = q.apply(lambda r: f'{r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] p={r.p_holm:.3g}', axis=1)
    print(q.pivot(index='score', columns='reference', values='diff').reindex(SC_MODEL).to_string())
    print('\nDECISION RULE (plan v3):', json.dumps(dec, indent=1))
    # ---- experiment 3
    S3, P3, I3 = exp3(PA)
    S3.to_csv(OUT / 'exp3_pooled_scores.csv', index=False); P3.to_csv(OUT / 'exp3_pairs.csv', index=False); I3.to_csv(OUT / 'exp3_interaction.csv', index=False)
    print('\n=== EXPERIMENT 3: pooled (all patients), 1-mm rings ===')
    print(S3[(S3.region == 'ring')].round(3).to_string(index=False))
    q = P3[(P3.region == 'ring') & (P3.reference == 'dist') & P3['subset'].isin(['pooled'] + CENTRES + [f'without_{c}' for c in CENTRES])].copy()
    q['diff'] = q.apply(lambda r: f'{r.mean_diff:+.3f} (n={r.n}, p={r.p_holm:.2g})', axis=1)
    print('\n--- ring AUC difference from distance: pooled, per centre, and with one centre left out ---')
    print(q.pivot(index='score', columns='subset', values='diff').reindex(SC_MODEL).to_string())
    print('\n--- centre effect on the AUC difference from distance (F test; centre variance LRT) ---')
    print(I3[I3.reference == 'dist'].round(4).to_string(index=False))
    # ---- experiment 4
    D4, M4 = exp4(NZ)
    D4.to_csv(OUT / 'exp4_draws.csv', index=False); M4.to_csv(OUT / 'exp4_summary.csv', index=False)
    print('\n=== EXPERIMENT 4: registration noise (random shift of the recurrence mask; mean over draws [min, max] of the AUC difference from distance) ===')
    q = M4.copy(); q['txt'] = q.apply(lambda r: f'{r.mean_diff:+.3f} [{r.min_diff:+.3f},{r.max_diff:+.3f}] beats:{100 * r.share_draws_holm_sig:.0f}%', axis=1)
    print(q.pivot(index='score', columns=['split', 'mag_mm'], values='txt').reindex(['unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion', 'k']).to_string())
    # ---- experiment 5
    V5 = exp5(T); V5.to_csv(OUT / 'exp5_volume_saved.csv', index=False)
    print('\n=== EXPERIMENT 5: smallest plan volume that reaches the standard plan mean enhancing coverage (descriptive) ===')
    print(V5.round(3).to_string(index=False))
    # ---- experiments 2 and 6: side by side
    base = agg_main(T, B, C, PA)
    for k, v in base.items(): v.to_csv(OUT / f'base_{k}.csv', index=False)
    T2, B2, C2, AL2, ids = variant_nogliodil(T, B, C, AL)
    v2 = agg_main(T2, B2, C2, pa_dict(AL2))
    idh = resolve_idh()
    keep = lambda df: df[~df.subject.isin(idh)] if 'subject' in df.columns else df[~df.index.isin(idh)]
    v6 = agg_main(keep(T), keep(B), keep(C), pa_dict(AL[~AL.subject.isin(idh)])) if idh else None
    for nm, var in (('exp2_nogliodil', v2), ('exp6_idh', v6)):
        if var is None:
            log(f'{nm}: skipped (no IDH-mutant IDs resolved)'); continue
        for k in base:
            cmp_ = compare(base[k], var[k], KEYS[k]); cmp_.to_csv(OUT / f'{nm}_{k}.csv', index=False)
    for nm, var, lab in (('exp2_nogliodil', v2, f'GliODIL maps of {ids} removed; fusion and k from three models'), ('exp6_idh', v6, f'IDH-mutant removed: {idh}')):
        if var is None: continue
        print(f'\n=== {nm.upper()}: {lab} ===')
        c = compare(base['cov_summary'], var['cov_summary'], KEYS['cov_summary'])
        c = c[(c.group == 'all') & (c.target == 'enh')]
        print('Table 5 (enhancing coverage, all patients), change:')
        print(c[['split'] + [f'{p}_{x}' for p in ['standard', 'unet_published', 'unet', 'sbtc', 'gliodil', 'pinngbm', 'rank_fusion'] for x in ('base', 'new')]].round(2).to_string(index=False))
        h = compare(base['hyp'], var['hyp'], KEYS['hyp'])
        print('Table 7 (hypotheses): diff / mean and p, base -> new')
        print(h[['split', 'test', 'n_base', 'n_new', 'diff_pp_base', 'diff_pp_new', 'p_base', 'p_new', 'mean_a_%_base', 'mean_a_%_new']].round(4).to_string(index=False))
        t8 = compare(base['t8'], var['t8'], KEYS['t8'])
        print('Table 8 (mean AUC), base -> new, max |change| per region and set:')
        print(t8.assign(abs_chg=t8['mean_auc_change'].abs()).groupby(['region', 'split'])['abs_chg'].max().round(4).to_string())
        cc = compare(base['cons'], var['cons'], KEYS['cons'])
        print('Consensus results, k=4:')
        print(cc[cc.k == 4][['split', 'share_volume_%_base', 'share_volume_%_new', 'share_enh_%_base', 'share_enh_%_new', 'density_per_1000_base', 'density_per_1000_new']].round(2).to_string(index=False))
    meta = {'script': 'step10_supervisor_checks_v1.py', 'status': 'post hoc, exploratory', 'plan_sha256': PLAN_SHA, 'split_sha256': SPLIT_SHA,
            'n_dev': len(DEVL), 'n_test': len(TESTL), 'bootstrap': {'n': N_BOOT, 'seed': 0}, 'cv_seed': CV_SEED, 'domain_mm': DOM_MM,
            'eligibility': {'min_vox': MIN_VOX, 'min_rec': MIN_REC}, 'degenerate_gliodil': GLIODIL_DEGEN, 'idh_mutant_ids': idh,
            'env': {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
                    'sklearn': sklearn.__version__, 'nibabel': nibabel.__version__},
            'run_utc': datetime.now(timezone.utc).isoformat()}
    (OUT / 'run_meta.json').write_text(json.dumps(meta, indent=2))
    log(f'Stage 4 done in {(time.time() - t0) / 60:.1f} min')


# ============================================================ run all stages
import sys
T_ALL = time.time()
stage1(); stage2(); stage3(); stage4()
(OUT / 'run_log.txt').write_text('\n'.join(LOG))
(OUT / 'DONE').write_text(datetime.now(timezone.utc).isoformat())
log(f'All stages finished in {(time.time() - T_ALL) / 60:.1f} min. Saved: {sorted(p.name for p in OUT.iterdir())}')
