import os
DATA=os.environ.get('GBM_DATA','data'); OUT=os.environ.get('GBM_OUT','out'); os.makedirs(OUT,exist_ok=True)
import pandas as pd, numpy as np
sc=pd.read_csv(DATA+'/exp1_scores.csv'); pr=pd.read_csv(DATA+'/exp1_pairs.csv')
m4=pd.read_csv(DATA+'/p4_means.csv'); p4=pd.read_csv(DATA+'/p4_pairs.csv'); vs=pd.read_csv(DATA+'/p4_volume_saved.csv'); gr=pd.read_csv(DATA+'/p4_groups.csv')
def f3(x): return f'{x:.3f}'
def sg(x,d=2): 
    s=f'{x:+.{d}f}'; return s.replace('-','$-$')
def pfmt(p):
    if p>=0.995: return '1'
    if p<0.001: 
        e=int(np.floor(np.log10(p))); m=p/10**e; return f'{m:.1f}$\\times10^{{{e}}}$'
    return f'{p:.3f}' if p<0.1 else f'{p:.2f}'
# ---------------- AUC table
names=[('dist','Distance to whole tumour'),('dcore','Distance to tumour core'),('wm','White-matter probability'),('anat','Anatomy-only model'),
       None,('k','Consensus count $k$'),('unet','U-Net'),('sbtc','LOTI'),('gliodil','GliODIL'),('pinngbm','PINN-GBM'),('rank_fusion','Rank fusion')]
refs=[('dist','a'),('dcore','b'),('wm','c'),('anat','d')]
regs=['ring','shell','inside']; spl=['dev','test']
def val(reg,s,score): 
    r=sc[(sc.region==reg)&(sc.split==s)&(sc.score==score)]; return float(r.mean_auc.iloc[0])
def nn(reg,s): return int(sc[(sc.region==reg)&(sc.split==s)].n.iloc[0])
def marks(reg,s,score):
    out=''
    for ref,l in refs:
        r=pr[(pr.region==reg)&(pr.split==s)&(pr.score==score)&(pr.reference==ref)]
        if len(r) and r.p_holm.iloc[0]<0.05 and r.mean_diff.iloc[0]>0: out+=l
    return out
lines=[]
lines.append(r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}'); lines.append(r'\toprule')
lines.append(r' & \multicolumn{2}{c}{1-mm rings (1--30 mm)} & \multicolumn{2}{c}{Outside-tumour shells} & \multicolumn{2}{c}{Inside the tumour} \\')
lines.append(r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}')
hdr='Score'
for reg in regs:
    for s in spl: hdr+=f' & {"Dev" if s=="dev" else "Test"} ($n={nn(reg,s)}$)'
lines.append(hdr+r' \\'); lines.append(r'\midrule')
best={}
for reg in regs:
    for s in spl:
        best[(reg,s)]=max(val(reg,s,x) for x,_ in [n for n in names if n and n[0] in('k','unet','sbtc','gliodil','pinngbm','rank_fusion')])
for n in names:
    if n is None: lines.append(r'\midrule'); continue
    key,lab=n; row=lab; ismodel=key in('k','unet','sbtc','gliodil','pinngbm','rank_fusion')
    for reg in regs:
        for s in spl:
            v=val(reg,s,key); t=f3(v)
            if key=='dist' and reg=='inside': t=r'0.500$^{e}$'
            if ismodel:
                if abs(v-best[(reg,s)])<1e-12: t=r'\textbf{'+t+'}'
                mk=marks(reg,s,key)
                if mk: t+=r'$^{'+','.join(mk)+'}$'
            row+=' & '+t
    lines.append(row+r' \\')
lines.append(r'\bottomrule\end{tabular*}')
open(OUT+'/tab_auc.tex','w').write('\n'.join(lines)+'\n')
# ---------------- coverage table
order=[('standard','Standard plan (15 mm)'),('anat','Anatomy-only plan'),('anat_loco','Anatomy-only, leave-one-centre-out'),('anat_nl','Anatomy-only, non-linear'),('unet','U-Net'),('sbtc','LOTI'),('gliodil','GliODIL'),('pinngbm','PINN-GBM'),('rank_fusion','Rank fusion'),('anat+rank_fusion','Anatomy + rank fusion')]
def mean(s,p):
    r=m4[(m4.split==s)&(m4.plan==p)]; return float(r['mean_cov_%'].iloc[0])
def pair(fam,a,ref):
    r=p4[(p4.split=='test')&(p4.family==fam)&(p4.a==a)&(p4.reference==ref)]; return r.iloc[0] if len(r) else None
famstd='6_minus_standard_table5'
def ci(a): return f'{sg(a.diff_pp)} [{sg(a.ci_low)}, {sg(a.ci_high)}]'
L=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrllllc@{}}',r'\toprule',
   r' & \multicolumn{2}{c}{Mean coverage (\%)} & \multicolumn{2}{c}{Test, vs standard plan} & \multicolumn{3}{c}{Test, vs anatomy-only plan} \\',
   r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-8}',
   r'Plan & Dev & Test & Difference, pp [95\% CI] & Holm $p$ & Difference, pp [95\% CI] & Holm $p$ & Equiv.$^{a}$ \\',r'\midrule']
for key,lab in order:
    row=lab+f' & {mean("dev",key):.1f} & {mean("test",key):.1f}'
    if key=='standard': row+=' & -- & -- & -- & -- & --'
    else:
        a=pair(famstd,key,'standard')
        c1,c2=(ci(a),pfmt(a.p_holm)) if a is not None else ('--','--')
        if key=='anat': c3=c4=c5='--'
        elif key in('anat_loco','anat_nl'): c3=c4=c5='--'
        else:
            b=pair('1_model_minus_anat',key,'anat')
            if b is None: b=pair('3_added_value_anat+model_minus_anat',key,'anat')
            c3,c4,c5=ci(b),pfmt(b.p_holm),('yes' if b.equiv_pm2pp else 'no')
        row+=f' & {c1} & {c2} & {c3} & {c4} & {c5}'
    L.append(row+r' \\')
    if key in('standard','anat_nl'): L.append(r'\midrule')
L+=[r'\bottomrule\end{tabular*}']
open(OUT+'/tab_cov4.tex','w').write('\n'.join(L)+'\n')
# ---------------- volume saved
vl=[(r'rank_fusion','Rank fusion'),('unet','U-Net'),('anat','Anatomy-only plan'),('anat_nl','Anatomy-only, non-linear'),('anat+rank_fusion','Anatomy + rank fusion'),('dcore','Core-distance plan (= standard)')]
V=[r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcc@{}}',r'\toprule',r'Plan & Development & Test \\',r'\midrule']
for k,lab in vl:
    row=lab
    for s in ['dev','test']:
        r=vs[(vs.split==s)&(vs.plan==k)].iloc[0]
        t=f'{r.crossing_volume_fraction:.2f} ({r.ci_low_fraction:.2f}--{r.ci_high_fraction:.2f})'
        if r.share_resamples_reaching<0.999: t+=f'$^{{f}}$'
        row+=' & '+t
    V.append(row+r' \\')
V+=[r'\bottomrule\end{tabular*}']
open(OUT+'/tab_volume.tex','w').write('\n'.join(V)+'\n')
# ---------------- groups
G=[r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrrr@{}}',r'\toprule',r'Set & Group & $n$ & Std. & Anat. & Fusion & U-Net \\',r'\midrule']
nm={'all':'All','failure':'Failure','non-failure':'Non-failure'}
for s in ['dev','test']:
    for g in ['failure','non-failure','TUM','LUMIERE','RHUH']:
        r=gr[(gr.split==s)&(gr.group==g)].iloc[0]
        G.append(f'{"Dev" if s=="dev" else "Test"} & {nm.get(g,g)} & {int(r.n)} & {r["standard_%"]:.1f} & {r["anat_%"]:.1f} & {r["rank_fusion_%"]:.1f} & {r["unet_%"]:.1f} \\\\')
    if s=='dev': G.append(r'\midrule')
G+=[r'\bottomrule\end{tabular*}']
open(OUT+'/tab_groups.tex','w').write('\n'.join(G)+'\n')
