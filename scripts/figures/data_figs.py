"""Data figures from the result files: map accuracy (Fig. 6), robustness (Fig. 7), prototype cost scaling (Fig. A2).
Usage: python scripts/figures/data_figs.py
"""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#444444','ytick.color':'#444444',
    'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'legend.frameon':False,'pdf.fonttype':42})
U,O,M,G='#257de0','#f47230','#00b894','#8a8a8a'
from unison.paths import ROOT, RAW, run_path
FIG = ROOT / 'results' / 'figures'; FIG.mkdir(parents=True, exist_ok=True); OUT = str(FIG) + '/'
# ---- Fig 7: map accuracy
rows=json.load(open(RAW / 'map_accuracy' / 'T3_map_accuracy.json'))['rows']; NS=[250,500,1000,2500,5000]
fig,axs=plt.subplots(1,2,figsize=(6.6,2.5))
for ax,key,title in [(axs[0],'false_safe','False-safe rate (unsafe called safe)'),(axs[1],'over_cautious','Over-cautious rate (safe called unsafe)')]:
    for name,lab,c,ls,mk in [('svm','SVM (OE-CLBF)',O,'-','s'),('ours_mean','UNISON mean only ($\\beta=0$)',M,'--','^'),('ours','UNISON, $h=-(\\mu+2\\sigma)$',U,'-','o')]:
        m=[np.mean([r[name][key] for r in rows if r['N']==n]) for n in NS]; s=[np.std([r[name][key] for r in rows if r['N']==n]) for n in NS]
        ax.errorbar(NS,m,yerr=s,color=c,ls=ls,marker=mk,ms=4.5,lw=1.6,capsize=2,elinewidth=0.8,label=lab)
    ax.set_xscale('log'); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS]); ax.minorticks_off()
    ax.set_xlabel('LiDAR readings used for training'); ax.set_title(title,fontsize=9); ax.set_ylim(0,0.8)
axs[0].set_ylabel('Fraction of test points')
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=3,bbox_to_anchor=(0.5,1.06))
fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig(OUT+'fig7_map_accuracy.pdf',bbox_inches='tight')
# ---- Fig 9: robustness
def stat(path):
    R=[json.loads(l) for l in open(run_path(path))]; st=np.concatenate([r['status'] for r in R]); return (st==2).sum(), np.mean(st==1)
T7u=[0.1,0.15,0.2,0.25,0.3]; T8n=[0,0.005,0.01,0.025,0.05,0.1]
oe7=[stat('A_oeclbf')]+[stat(f'T7_oe_u{u:.2f}') for u in T7u[1:]]
un7=[stat('F_final')]+[stat(f'T7_ours_u{u:.2f}') for u in T7u[1:]]
oe8=[stat('A_oeclbf')]+[stat(f'T8_oe_n{n:.3f}') for n in T8n[1:]]
un8=[stat('F_final')]+[stat(f'T8_ours_n{n:.3f}') for n in T8n[1:]]
rep7=[0.99,0.95,0.92,0.89,0.84]; rep8=[0.99,0.95,0.93,0.94,0.91,0.86]
fig,axs=plt.subplots(1,4,figsize=(7.4,1.9)); axs=axs.reshape(2,2).T.copy()
for j,(x,oe,un,rep,xl) in enumerate([(T7u,oe7,un7,rep7,'LiDAR update time $T_u$ (s)'),(list(range(len(T8n))),oe8,un8,rep8,'LiDAR noise level $\\epsilon$ (m)')]):
    axs[0,j].plot(x,[a for a,_ in oe],color=O,marker='s',ms=3,lw=1.4,label='OE-CLBF (reproduction)')
    axs[0,j].plot(x,[a for a,_ in un],color=U,marker='o',ms=3,lw=1.4,label='UNISON')
    axs[1,j].plot(x,[b for _,b in oe],color=O,marker='s',ms=3,lw=1.4)
    axs[1,j].plot(x,[b for _,b in un],color=U,marker='o',ms=3,lw=1.4)
    axs[1,j].plot(x,rep,color=G,marker='d',ms=3,lw=1,ls=':',label='OE-CLBF (reported in [Gao et al.])')
    axs[1,j].set_xlabel(xl,fontsize=7); axs[0,j].set_xlabel(xl,fontsize=7); axs[0,j].set_ylim(-3,80); axs[1,j].set_ylim(0.8,1.005)


for a in (axs[0,0],axs[1,0]): a.set_xticks(T7u); a.set_xticklabels(['.1','.15','.2','.25','.3'])
for a in (axs[0,1],axs[1,1]): a.set_xticks(range(len(T8n))); a.set_xticklabels(['0','.005','.01','.025','.05','.1'])
for a in axs.ravel(): a.tick_params(labelsize=6.5)
axs[0,0].set_title('Collided robots (of 1200)',fontsize=7.5); axs[1,0].set_title('Success rate',fontsize=7.5); axs[0,1].set_title('Collided robots (of 1200)',fontsize=7.5); axs[1,1].set_title('Success rate',fontsize=7.5)
h1,l1=axs[0,0].get_legend_handles_labels(); h2,l2=axs[1,0].get_legend_handles_labels()
fig.legend(h1+h2,l1+l2,loc='upper center',ncol=3,bbox_to_anchor=(0.5,1.1),fontsize=7)
fig.tight_layout(rect=(0,0,1,0.97)); fig.savefig(OUT+'fig9_robustness.pdf',bbox_inches='tight')
print('T7',oe7,un7); print('T8',oe8,un8)
# ---- Fig A2: cost scaling (prototype benchmark)
fig,ax=plt.subplots(figsize=(3.3,2.2))
x=[1,10,40]; ax.plot(x,[11,22,146],color=O,marker='s',lw=1.8,label='SVM: fit on pooled scans')
ax.plot(x,[2.9+17,2.9+17,3.1+17],color=U,marker='o',lw=1.8,label='UNISON: add one scan + factorise')
ax.set_xlabel('Scans pooled by one robot'); ax.set_ylabel('Time per step (ms)'); ax.set_xticks(x)
ax.legend(fontsize=7.5,loc='upper left'); fig.tight_layout(); fig.savefig(OUT+'figA2_cost_scaling.pdf',bbox_inches='tight')
