import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','xtick.color':'#444','ytick.color':'#444'})
DC={'COVID-19':'#D1495B','INFLUENZA':'#00798C','ILI':'#EDAE49','RSV':'#5E4B8B'}; INK='#1B2A41'; OLD='#B8BDC4'
n=pd.read_csv('new_feats.csv'); o=pd.read_csv('old_feats.csv')
EV={'CASES':'cases','DEATHS':'deaths','HOSPITALIZATIONS':'hosp. admissions','HOSPITALIZATION_RATE':'hosp. rate','PERCENT_ED_VISITS':'% ED visits','PERCENT_UNWEIGHTED':'% unweighted','PERCENT_WEIGHTED':'% weighted'}
NM={'COVID-19':'COVID-19','INFLUENZA':'Influenza','ILI':'ILI','RSV':'RSV'}
groups=list(n.groupby(['disease','event']).size().index)[::-1]
def panel(ax,col,title,xl):
    pos=[];lab=[]
    for i,(d,e) in enumerate(groups):
        y=i*1.0
        v=n[(n.disease==d)&(n.event==e)][col].dropna()
        b=ax.boxplot(v,positions=[y-0.18],orientation='horizontal',widths=0.32,patch_artist=True,showfliers=False,medianprops=dict(color='white',lw=1.6),whiskerprops=dict(color=DC[d]),capprops=dict(color=DC[d]))
        b['boxes'][0].set(facecolor=DC[d],edgecolor=DC[d])
        w=o[(o.disease==d)&(o.event==e)][col].dropna()
        if len(w):
            b=ax.boxplot(w,positions=[y+0.18],orientation='horizontal',widths=0.32,patch_artist=True,showfliers=False,medianprops=dict(color=INK,lw=1.6),whiskerprops=dict(color='#888'),capprops=dict(color='#888'))
            b['boxes'][0].set(facecolor=OLD,edgecolor='#999')
        pos.append(y); lab.append(f'{NM[d]} · {EV[e]}')
    ax.set_yticks(pos,lab,fontsize=9.5); ax.set_title(title,loc='left',color=INK,fontsize=11.5); ax.set_xlabel(xl,fontsize=10)
    ax.grid(axis='x',color='#e5e5e5'); ax.set_axisbelow(True)
fig,ax=plt.subplots(1,3,figsize=(14,5.6),constrained_layout=True,sharey=True)
panel(ax[0],'entropy','(a) Shannon entropy','bits'); panel(ax[1],'PE','(b) Permutation entropy (order 3)','normalized'); panel(ax[2],'duration','(c) Core duration','weeks (onset to end)')
fig.legend(handles=[Patch(color='#555',label='v2 respiratory (box colour = disease)'),Patch(color=OLD,label='v1 released rows, same disease/event')],loc='lower center',bbox_to_anchor=(0.5,-0.06),ncol=2,frameon=False,fontsize=10)
fig.savefig('fig_entropy.png',dpi=200,bbox_inches='tight'); plt.close()
# skew/kurtosis
fig,ax=plt.subplots(1,4,figsize=(14,4),constrained_layout=True,sharex=True,sharey=True)
for a,d in zip(ax,['COVID-19','INFLUENZA','ILI','RSV']):
    w=o[o.disease==d]; v=n[n.disease==d]
    a.scatter(v['skewness'],v['kurtosis'],s=3,alpha=.15 if len(v)>3000 else .35,color=DC[d],lw=0,rasterized=True)
    a.scatter(w['skewness'],w['kurtosis'],s=5,alpha=.6,color='#555',lw=0,marker='x' if False else 'o',facecolors='none' if False else '#6b7280')
    a.axhline(0,color='#999',lw=.8); a.axvline(0,color='#999',lw=.8)
    pk=(v['kurtosis']<0).mean(); ps=(v['skewness']>0).mean(); pk0=(w['kurtosis']<0).mean(); ps0=(w['skewness']>0).mean()
    a.set_title(NM[d],loc='left',color=DC[d],fontsize=12,fontweight='bold')
    a.text(0.03,0.98,f'v2 n={len(v):,}: {pk:.0%} platykurtic, {ps:.0%} right-skewed\nv1 n={len(w):,}: {pk0:.0%} platykurtic, {ps0:.0%} right-skewed',transform=a.transAxes,va='top',fontsize=8.3,color=INK)
    a.set_xlabel('skewness',fontsize=10)
ax[0].set_ylabel('excess kurtosis',fontsize=10); ax[0].set_ylim(-2,6); ax[0].set_xlim(-1.5,1.8)
fig.savefig('fig_skewkurt.png',dpi=200); plt.close()
