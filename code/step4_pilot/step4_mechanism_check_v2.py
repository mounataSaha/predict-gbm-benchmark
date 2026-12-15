# step4_mechanism_check_v2.py
# v2: tumour labels rounded (np.rint) before masking; adds the shuffled-weights tract control.
# Exploratory mechanism check on the DEVELOPMENT set only (test set untouched).
# Question: are enhancing recurrence voxels MISSED by the plan located along the tumour's own tracts,
# beyond what distance from the tumour already explains?
# Run with exec() in the same Colab session after step4_pilot_partB_v3.py.
from scipy.ndimage import distance_transform_edt, binary_fill_holes
from scipy.stats import rankdata, wilcoxon

SHELLS = [(0, 15), (15, 30), (30, 50), (50, 1e9)]          # mm from the pre-op tumour
MIN_MISSED = 20                                             # skip subjects with fewer missed voxels
rng_m = np.random.default_rng(2026)

def auc(score, label):
    # Mann-Whitney AUC: probability that a missed-recurrence voxel scores higher than a non-recurrence voxel
    pos, neg = int(label.sum()), int((~label).sum())
    if pos < 10 or neg < 10:
        return np.nan
    r = rankdata(score)
    return (r[label].sum() - pos * (pos + 1) / 2) / (pos * neg)

def shell_auc(score, label, dist):
    # Distance-stratified AUC, weighted by missed voxels per shell (removes the distance effect)
    vals, wts = [], []
    for lo, hi in SHELLS:
        m = (dist >= lo) & (dist < hi)
        a = auc(score[m], label[m])
        if not np.isnan(a):
            vals.append(a); wts.append(int(label[m].sum()))
    return float(np.average(vals, weights=wts)) if vals else np.nan

rows_m = []
t0 = time.time()
for i, s in enumerate(DEV, 1):
    d = DATA / s
    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    b = np.flatnonzero(binary_fill_holes(brain))
    in_brain = brain.ravel()[b]
    rec = load(d / 'recurrence_preop.nii.gz').ravel()[b]
    tum_mask = np.isin(np.rint(load(d / 'tumor_seg.nii.gz')), [1, 2, 3])
    assert tum_mask.any(), f'{s}: empty tumour mask'
    tumour = np.flatnonzero(tum_mask.ravel())
    dist = distance_transform_edt(~tum_mask).ravel()[b]          # mm, 1 mm isotropic grid
    u = sigmoid(load(d / 'unet_pred.nii.gz').ravel()[b])
    std = (load(d / 'standard_plan.nii.gz') > 0).ravel()[b]
    V = int(std.sum())
    idx, _ = topv(u, V)
    plan_u = np.zeros(b.size, bool); plan_u[idx] = True
    T, _ = prior_from_tracts(SUP_T, P_T, b, tumour, W_OWN[s])
    Ts, _ = prior_from_tracts(SUP_T, P_T, b, tumour, W_OWN[DONOR[s]])
    Tm, _ = prior_from_tracts(SUP_M, P_M, b, tumour)
    enh = (rec == 3) & in_brain

    for ref_name, plan in [('unet_same_rule', plan_u), ('standard_plan', std)]:
        outside = ~plan & in_brain
        missed = enh & outside
        n_m = int(missed.sum())
        r = {'subject': s, 'cohort': cohort_of[s], 'failure': fail_of[s], 'reference': ref_name,
             'n_enh': int(enh.sum()), 'n_missed': n_m, 'frac_missed': n_m / max(int(enh.sum()), 1)}
        if n_m >= MIN_MISSED:
            dm = dist[missed]
            r.update({'missed_dist_median_mm': float(np.median(dm)), 'missed_dist_p90_mm': float(np.percentile(dm, 90)),
                      **{f'missed_share_{lo}_{int(min(hi, 999))}mm': float(((dm >= lo) & (dm < hi)).mean()) for lo, hi in SHELLS},
                      'T_mean_missed': float(T[missed].mean()), 'Tm_mean_missed': float(Tm[missed].mean()),
                      'T_mean_outside': float(T[outside].mean()), 'Tm_mean_outside': float(Tm[outside].mean())})
            # Subsample non-recurrence outside voxels for speed; keep every missed voxel
            pool = np.flatnonzero(outside & ~enh)
            if pool.size > 200_000:
                pool = rng_m.choice(pool, 200_000, replace=False)
            sel = np.concatenate([np.flatnonzero(missed), pool])
            lab = np.zeros(sel.size, bool); lab[:n_m] = True
            r.update({'auc_T': auc(T[sel], lab), 'auc_Tmirror': auc(Tm[sel], lab), 'auc_Tshuf': auc(Ts[sel], lab),
                      'auc_unet': auc(u[sel], lab),
                      'auc_closeness': auc(-dist[sel], lab),
                      'shellauc_T': shell_auc(T[sel], lab, dist[sel]), 'shellauc_Tmirror': shell_auc(Tm[sel], lab, dist[sel]),
                      'shellauc_Tshuf': shell_auc(Ts[sel], lab, dist[sel]),
                      'shellauc_unet': shell_auc(u[sel], lab, dist[sel])})
        rows_m.append(r)
    if i % 20 == 0:
        print(f'  {i}/{len(DEV)} subjects, {(time.time()-t0)/60:.1f} min')

mech = pd.DataFrame(rows_m)
mech.to_csv(OUT / 'mechanism_check_dev_v2.csv', index=False)
log(f'Mechanism check done: {len(DEV)} dev subjects in {(time.time()-t0)/60:.1f} min -> mechanism_check_dev_v2.csv')

pd.set_option('display.width', 250)
for ref_name in ['unet_same_rule', 'standard_plan']:
    q = mech[(mech.reference == ref_name) & mech['auc_T'].notna()]
    print(f'\n=== Missed enhancing recurrence vs {ref_name} (subjects with >= {MIN_MISSED} missed voxels) ===')
    for grp, g in [('failure', q[q.failure]), ('non-failure', q[~q.failure]), ('all', q)]:
        if len(g) < 3:
            continue
        print(f'\n[{grp}] n = {len(g)}')
        print(f'  missed distance from tumour, median of subject medians: {g.missed_dist_median_mm.median():.1f} mm '
              f'(p90 median {g.missed_dist_p90_mm.median():.1f} mm)')
        shares = g.filter(like='missed_share_').mean().mul(100).round(1)
        print('  share of missed voxels by distance shell (%):', shares.to_dict())
        for a, bb, label in [('auc_T', 'auc_Tshuf', 'raw AUC vs shuffled'), ('shellauc_T', 'shellauc_Tshuf', 'shell AUC vs shuffled'),
                             ('auc_T', 'auc_Tmirror', 'raw AUC vs mirrored'), ('shellauc_T', 'shellauc_Tmirror', 'shell AUC vs mirrored')]:
            x, y = g[a].values, g[bb].values
            ok = ~np.isnan(x) & ~np.isnan(y)
            p_pair = wilcoxon(x[ok], y[ok]).pvalue if ok.sum() >= 5 and np.any(x[ok] != y[ok]) else np.nan
            p_half = wilcoxon(x[ok] - 0.5).pvalue if ok.sum() >= 5 else np.nan
            print(f'  {label:22s} tract mean {np.nanmean(x):.3f} (median {np.nanmedian(x):.3f}) | control mean {np.nanmean(y):.3f} | '
                  f'tract vs control p={p_pair:.3g} | tract vs 0.5 p={p_half:.3g}')
        print(f'  distance-stratified AUC of U-Net score: {g.shellauc_unet.median():.3f}; '
              f'closeness-to-tumour raw AUC: {g.auc_closeness.median():.3f}')
print('\nReading guide: AUC 0.5 = no information. A tract signal needs the shell AUC of the tract prior clearly > 0.5 '
      'AND clearly > the shuffled control. p from Wilcoxon signed-rank (exploratory, dev only).')
