import sys; sys.path.insert(0,'/home/user/idobe')
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from segmentation import ProminenceSegmenter, WEEKLY, COVID_WEEKLY
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','axes.labelcolor':'#333','xtick.color':'#444','ytick.color':'#444'})
DC={'COVID-19':'#D1495B','INFLUENZA':'#00798C','ILI':'#EDAE49','RSV':'#5E4B8B'}
INK='#1B2A41'; PINK='#E75A8D'
L=pd.read_csv('/home/user/idobe/respiratory/data/series_long.csv.gz',parse_dates=['date'])
S=pd.read_csv('/home/user/idobe/respiratory/data/segments.csv',parse_dates=['start_date','end_date','peak_date'])
def ser(sid): d=L[L.series_id==sid].sort_values('date'); return d.date.values,d.value.values

# ---- Fig 1 analog: national series by source
ids=[('ILINET|ILI|PERCENT_UNWEIGHTED|national|US','ILINet · ILI % unweighted','ILI'),
('JHU_CSSE|COVID-19|CASES|national|US','JHU CSSE · COVID-19 weekly cases','COVID-19'),
('NHSN|COVID-19|HOSPITALIZATIONS|national|US','NHSN · COVID-19 admissions','COVID-19'),
('NHSN|INFLUENZA|HOSPITALIZATIONS|national|US','NHSN · influenza admissions','INFLUENZA'),
('NHSN|RSV|HOSPITALIZATIONS|national|US','NHSN · RSV admissions','RSV'),
('NSSP|INFLUENZA|PERCENT_ED_VISITS|national|US','NSSP · influenza % ED visits','INFLUENZA'),
('RESP_NET|RSV|HOSPITALIZATION_RATE|national|US','RESP-NET · RSV rate /100k','RSV'),
('RESP_NET|COVID-19|HOSPITALIZATION_RATE|national|US','RESP-NET · COVID-19 rate /100k','COVID-19')]
fig,ax=plt.subplots(4,2,figsize=(12,6.6),constrained_layout=True)
for a,(sid,t,d) in zip(ax.flat,ids):
    x,y=ser(sid); a.plot(x,y,color=DC[d],lw=1.2); a.set_title(t,fontsize=10.5,loc='left',color=INK)
    a.tick_params(labelsize=8.5); a.yaxis.set_major_formatter(matplotlib.ticker.EngFormatter(sep=''))
    for s in S[S.series_id==sid].itertuples(): a.axvspan(s.start_date,s.end_date,color=DC[d],alpha=.12,lw=0)
fig.savefig('fig_series.png',dpi=200); plt.close()

# ---- Fig 2 analog: segmentation example with pink cut lines
def seg_plot(ax,sid,covid,title,col):
    x,y=ser(sid); seg=ProminenceSegmenter(COVID_WEEKLY if covid else WEEKLY).segment(pd.to_datetime(x),y)
    ax.plot(x,y,color=col,lw=1.4)
    for s in seg:
        dur=s.offset-s.onset+1; ok=8<=dur<=51
        lo=max(s.onset-4,0); hi=min(s.offset+4,len(x)-1)
        ax.axvspan(x[lo],x[s.onset],color='#bbb',alpha=.25,lw=0); ax.axvspan(x[s.offset],x[hi],color='#bbb',alpha=.25,lw=0)
        ax.axvspan(x[s.onset],x[s.offset],color=col if ok else '#999',alpha=.15,lw=0)
        ax.axvline(x[s.end],color=PINK,ls='--',lw=1)
    ax.set_title(title,loc='left',fontsize=11,color=INK)
    ax.yaxis.set_major_formatter(matplotlib.ticker.EngFormatter(sep=''))
fig,ax=plt.subplots(2,1,figsize=(12,5.4),constrained_layout=True)
seg_plot(ax[0],'NHSN|COVID-19|HOSPITALIZATIONS|national|US',True,'NHSN national COVID-19 admissions (COVID_WEEKLY preset)',DC['COVID-19'])
seg_plot(ax[1],'ILINET|ILI|PERCENT_UNWEIGHTED|state|51' if (L.series_id=='ILINET|ILI|PERCENT_UNWEIGHTED|state|51').any() else 'ILINET|ILI|PERCENT_UNWEIGHTED|national|US',False,'ILINet Virginia ILI % unweighted (WEEKLY preset); grey = dropped, longer than 51 weeks',DC['ILI'])
fig.savefig('fig_segexample.png',dpi=200); plt.close()

# ---- Schematic on NHSN national influenza, 2 seasons
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_prominences
x,y=ser('NHSN|INFLUENZA|HOSPITALIZATIONS|national|US'); x=pd.to_datetime(x)
m=(x>='2022-08-01')&(x<='2024-08-01'); xs,ys=x[m],y[m]
seg=ProminenceSegmenter(WEEKLY).segment(xs,ys)
sm=gaussian_filter1d(np.sqrt(ys),1.5)
fig,ax=plt.subplots(1,2,figsize=(13,4.6),constrained_layout=True,gridspec_kw={'width_ratios':[1,1.15]})
a=ax[0]; a.plot(xs,np.sqrt(ys),color='#9aa',lw=1,label='√(weekly count)'); a.plot(xs,sm,color=INK,lw=2,label='Gaussian smooth, σ = 1.5 wk')
pk=[s.peak for s in seg]; pr=peak_prominences(sm,pk)[0]
for p,v in zip(pk,pr):
    a.annotate('',xy=(xs[p],sm[p]),xytext=(xs[p],sm[p]-v),arrowprops=dict(arrowstyle='<->',color=DC['INFLUENZA'],lw=1.6))
    a.text(xs[p]+pd.Timedelta(days=24),sm[p]-v/2,'prominence\n≥ 0.15 × local max\n≥ 5 × noise sd',fontsize=8.5,color=DC['INFLUENZA'],va='center')
    a.plot(xs[p],sm[p],'o',color=DC['INFLUENZA'])
for s in seg[:-1]: a.axvline(xs[s.end],color=PINK,ls='--',lw=1.3)
a.text(xs[seg[0].end],60,' cut at lowest\n point between\n peaks',color=PINK,fontsize=8.5,va='top')
a.set_title('1–3  Stabilise, smooth, keep prominent peaks, cut at troughs',loc='left',fontsize=11,color=INK); a.legend(frameon=False,fontsize=8.5,loc='upper center',bbox_to_anchor=(0.62,1.0))
a=ax[1]; a.plot(xs,ys,color='#9aa',lw=1); smo=sm**2; a.plot(xs,smo,color=INK,lw=2)
for s in seg:
    base=smo[s.start]; thr=base+0.10*(smo[s.peak]-base)
    a.hlines(thr,xs[s.start],xs[s.end],color='#E08E0B',ls=':',lw=1.5)
    lo=max(s.onset-4,0); hi=min(s.offset+4,len(xs)-1)
    a.axvspan(xs[lo],xs[s.onset],color='#bbb',alpha=.35,lw=0); a.axvspan(xs[s.offset],xs[hi],color='#bbb',alpha=.35,lw=0)
    a.axvspan(xs[s.onset],xs[s.offset],color=DC['INFLUENZA'],alpha=.15,lw=0)
    a.annotate('',xy=(xs[s.offset],smo[s.peak]*1.04),xytext=(xs[s.onset],smo[s.peak]*1.04),arrowprops=dict(arrowstyle='<->',color=INK))
    a.text(xs[s.onset]+(xs[s.offset]-xs[s.onset])/2,smo[s.peak]*1.07,f'duration {s.offset-s.onset+1} wk (keep 8–51)',ha='center',fontsize=8.5,color=INK)
for s in seg[:-1]: a.axvline(xs[s.end],color=PINK,ls='--',lw=1.3)
a.text(xs[seg[0].onset],thr*1.3,'onset/offset = 10% of rise\nabove trough baseline',fontsize=8.5,color='#B06E00',ha='right')
a.text(xs[seg[1].offset+5],smo[seg[1].peak]*0.45,'grey = 4-wk\ncontext padding',fontsize=8.5,color='#555',ha='left')
a.set_ylim(top=smo[[s.peak for s in seg]].max()*1.15)
a.yaxis.set_major_formatter(matplotlib.ticker.EngFormatter(sep=''))
a.set_title('4–5  Trim to onset→offset, add context, filter length',loc='left',fontsize=11,color=INK)
for a in ax: a.tick_params(labelsize=9)
fig.savefig('fig_schematic.png',dpi=200); plt.close()
print([ (s.start,s.onset,s.peak,s.offset,s.end) for s in seg])
