import os
DATA=os.environ.get('GBM_DATA','data'); OUT=os.environ.get('GBM_OUT','out'); os.makedirs(OUT,exist_ok=True)
# Build supplementary tables 6-11 from the real result CSVs (no numbers typed by hand)
import pandas as pd
R=DATA+'/'
SC=['unet','sbtc','gliodil','pinngbm','rank_fusion','k']
NM={'unet':'U-Net','sbtc':'LOTI','gliodil':'GliODIL','pinngbm':'PINN-GBM','rank_fusion':'Rank fusion','k':'Consensus $k$'}
RG={'ring':'1-mm rings','shell':'Outside-tumour shells','inside':'Inside the tumour'}
def sg(x,d=3):
    s=f'{abs(x):.{d}f}'
    if round(abs(x),d)==0: return s
    return ('$+$' if x>0 else '$-$')+s
def pl(x,d):
    s=f'{abs(x):.{d}f}'
    return ('$-$' if x<0 and round(abs(x),d)>0 else '')+s
def cell(r,d=3):
    star='$^{\\dagger}$' if (r.p_holm<0.05 and r.ci_low>0) else ''
    return f'{sg(r.mean_diff,d)} [{pl(r.ci_low,d)}, {pl(r.ci_high,d)}]{star}'
def pick(df,**kw):
    m=df
    for k,v in kw.items(): m=m[m[k]==v]
    assert len(m)==1,(kw,len(m)); return m.iloc[0]
P=pd.read_csv(R+'exp1_pairs.csv'); A=pd.read_csv(R+'exp1_added_value.csv'); S=pd.read_csv(R+'exp1_scores.csv')
def t_rank(split,label,tab):
    L=[f'\\begin{{table*}}[!t]\n\\caption{{Ranking of enhancing recurrence beyond references, {label} set: per-patient AUC of each score minus the AUC of each reference (mean difference [95\\% patient-bootstrap CI]). $\\dagger$: lower CI limit above 0 and Holm-adjusted $p<0.05$ over the six scores within region and set. The last column is the AUC of anatomy-only model plus the score minus the AUC of the anatomy-only model alone (model fitted on development patients).}}\n\\label{{{tab}}}\n\\tabfont\n\\begin{{tabularx}}{{\\textwidth}}{{@{{}}lYYYY@{{}}}}\n\\toprule\nScore & vs whole-tumour distance & vs core distance & vs anatomy-only model & Added value over anatomy-only\\\\\n\\midrule']
    for i,rg in enumerate(['ring','shell','inside']):
        n=pick(S,region=rg,split=split,score='unet').n
        L.append(f'\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{RG[rg]} ($n={int(n)}$)}}}}\\\\')
        for s in SC:
            row=[NM[s]]
            for ref in ('dist','dcore','anat'):
                row.append(cell(pick(P,region=rg,split=split,score=s,reference=ref)))
            row.append(cell(pick(A,region=rg,split=split,score=s)))
            L.append(' & '.join(row)+'\\\\')
        if i<2: L.append('\\midrule')
    L.append('\\bottomrule\n\\end{tabularx}\n\\tabnote{Whole-tumour distance has AUC 0.5 inside the tumour by construction. Eligibility rules and recurrence-voxel weighting as in the main text. The comparisons with the other references (enhancing-tumour distance, signed distance, nearest tumour label, CSF, grey-matter and white-matter probability, non-linear anatomy model) are in the result files.}\n\\end{table*}\n')
    return '\n'.join(L)
out=t_rank('dev','development','tab:rankdev')+'\n'+t_rank('test','test','tab:ranktest')
# pooled / per-centre / LOCO
C=pd.read_csv(R+'exp3_pairs.csv')
L=['\\begin{table*}[!t]\n\\caption{Pooled and per-centre ranking analysis (1-mm rings, development and test patients together): AUC of each score minus AUC of the reference, mean difference [95\\% patient-bootstrap CI]. $\\dagger$: lower CI limit above 0 and Holm-adjusted $p<0.05$ (Holm within each centre or subset). Anatomy (LOCO): anatomy-only model refitted on development patients of the other two centres and scored in the held-out centre.}\n\\label{tab:centre}\n\\tabfont\n\\begin{tabularx}{\\textwidth}{@{}llYYYY@{}}\n\\toprule\nSubset ($n$) & Score & vs whole-tumour distance & vs white-matter probability & vs anatomy-only model & vs anatomy (LOCO)\\\\\n\\midrule']
subs=[('pooled','All patients'),('TUM','TUM'),('LUMIERE','LUMIERE'),('RHUH','RHUH')]
for i,(sb,lab) in enumerate(subs):
    n=int(pick(C,subset=sb,region='ring',score='unet',reference='dist').n)
    for j,s in enumerate(SC):
        row=[f'{lab} ({n})' if j==0 else '',NM[s]]
        for ref in ('dist','wm','anat','anat_loco'):
            m=C[(C.subset==sb)&(C.region=='ring')&(C.score==s)&(C.reference==ref)]
            row.append(cell(m.iloc[0]) if len(m) else '--')
        L.append(' & '.join(row)+'\\\\')
    if i<len(subs)-1: L.append('\\midrule')
L.append('\\bottomrule\n\\end{tabularx}\n\\tabnote{-- : not computed for this subset (the pooled analysis has no leave-one-centre-out refit; the all-patient comparison with the anatomy-only model uses the model fitted on all development patients). $n$: patients with at least one eligible ring.}\n\\end{table*}\n')
out+='\n'.join(L)+'\n'
# leave-one-centre-out subsets
L=['\\begin{table*}[!t]\n\\caption{Leave-one-centre-out check (1-mm rings): AUC of each score minus whole-tumour distance in the two remaining centres pooled (mean difference [95\\% CI]). $\\dagger$: lower CI limit above 0 and Holm-adjusted $p<0.05$.}\n\\label{tab:loco}\n\\tabfont\n\\begin{tabularx}{\\textwidth}{@{}lYYY@{}}\n\\toprule\nScore & Without TUM & Without LUMIERE & Without RHUH\\\\\n\\midrule']
for s in SC:
    row=[NM[s]]
    for sb in ('without_TUM','without_LUMIERE','without_RHUH'):
        row.append(cell(pick(C,subset=sb,region='ring',score=s,reference='dist'),2))
    L.append(' & '.join(row)+'\\\\')
L.append('\\bottomrule\n\\end{tabularx}\n\\end{table*}\n')
out+='\n'.join(L)+'\n'
# interaction
I=pd.read_csv(R+'exp3_interaction.csv')
L=['\\begin{table*}[!t]\n\\caption{Centre effect on the per-patient AUC difference from a reference (one-way $F$ test over three centres, and likelihood-ratio test of a random centre intercept). Unadjusted $p$ values; with only three centres the variance test is interpreted cautiously. $\\tau^2$: estimated variance of the centre intercept.}\n\\label{tab:interaction}\n\\tabfont\n\\begin{tabular}{@{}llrrrr@{}}\n\\toprule\nRegion & Score (vs) & $F$ & $p_F$ & $\\tau^2$ & $p_{\\mathrm{LRT}}$\\\\\n\\midrule']
def pv(x): return f'{x:.3f}' if x>=0.001 else f'{x:.1e}'.replace('e-0','\\times10^{-').replace('e-','\\times10^{-')+'}' if False else (f'{x:.3f}' if x>=0.001 else '$<0.001$')
for rg in ('ring','inside'):
    for s in SC:
        for ref,rl in (('dist','distance'),('wm','WM')):
            r=pick(I,region=rg,score=s,reference=ref)
            L.append(f'{RG[rg] if (s==SC[0] and ref=="dist") else ""} & {NM[s]} ({rl}) & {r.F_centre_effect:.2f} & {pv(r.p_F)} & {r.tau2_centre:.4f} & {pv(r.p_lrt_tau2)}\\\\')
    if rg=='ring': L.append('\\midrule')
L.append('\\bottomrule\n\\end{tabular}\n\\tabnote{WM: white-matter probability. A $\\tau^2$ of zero or near zero puts the likelihood-ratio test on the boundary of the parameter space.}\n\\end{table*}\n')
out+='\n'.join(L)+'\n'
# registration noise
N=pd.read_csv(R+'exp4_summary.csv')
L=['\\begin{table*}[!t]\n\\caption{Registration-noise robustness (E4): the recurrence mask was shifted by a random 3-D vector of 1 or 2 mm (20 draws per patient and length); 1-mm ring AUC of each score and its difference from whole-tumour distance across draws. A draw counts as significant if the Holm-adjusted test of the score against distance was significant.}\n\\label{tab:noise}\n\\tabfont\n\\begin{tabularx}{\\textwidth}{@{}llYYYYY@{}}\n\\toprule\nSet & Shift & Score & Mean AUC & Mean difference (range) & Draws with difference $>0$ & Draws significant\\\\\n\\midrule']
for sp in ('dev','test'):
    for mg in (0.0,1.0,2.0):
        for j,s in enumerate(SC):
            r=pick(N,split=sp,mag_mm=mg,score=s)
            lab='Development' if sp=='dev' else 'Test'
            shift='none' if mg==0 else f'{int(mg)} mm'
            rng='' if mg==0 else f' ({r.min_diff:.3f} to {r.max_diff:.3f})'
            L.append(f'{lab if (mg==0 and j==0) else ""} & {shift if j==0 else ""} & {NM[s]} & {r.mean_auc:.3f} & {r.mean_diff:.3f}{rng} & {100*r.share_draws_diff_gt0:.0f}\\% & {100*r.share_draws_holm_sig:.0f}\\%\\\\')
        L.append('\\addlinespace[2pt]')
    if sp=='dev': L.append('\\midrule')
L.append('\\bottomrule\n\\end{tabularx}\n\\tabnote{Without shift there is a single run; with shift each row summarises 20 draws. Draws with difference $>0$: share of draws in which the mean AUC of the score exceeded that of whole-tumour distance.}\n\\end{table*}\n')
out+='\n'.join(L)+'\n'
open(OUT+'/supp_t6.txt','w').write(out)
print(len(out.splitlines()),'lines')
