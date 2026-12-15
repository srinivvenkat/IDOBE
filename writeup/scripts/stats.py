import pandas as pd, numpy as np, json
R='/home/user/idobe/'
cols=[str(i) for i in range(60)]
def feats(df):
    X=df[cols].to_numpy(float)
    out=[]
    for x in X:
        x=x[~np.isnan(x)]; x=np.clip(x,0,None); s=x.sum()
        if s<=0 or len(x)<4: out.append((np.nan,)*4); continue
        p=x/s; nz=p[p>0]; H=-(nz*np.log2(nz)).sum()
        # permutation entropy dx=3 (ordpy ties: stable argsort)
        w=np.lib.stride_tricks.sliding_window_view(x,3); pat=np.argsort(w,axis=1,kind='stable')
        code=pat[:,0]*9+pat[:,1]*3+pat[:,2]; _,c=np.unique(code,return_counts=True); q=c/c.sum()
        PE=-(q*np.log2(q)).sum()/np.log2(6)
        t=np.arange(len(x)); mu=(t*p).sum(); sd=np.sqrt(((t-mu)**2*p).sum())
        sk=((t-mu)**3*p).sum()/sd**3; ku=((t-mu)**4*p).sum()/sd**4-3
        out.append((H,PE,sk,ku))
    return pd.DataFrame(out,columns=['entropy','PE','skewness','kurtosis'],index=df.index)
new=pd.read_csv(R+'respiratory/data/outbreaks_respiratory.csv').merge(pd.read_csv(R+'respiratory/data/outbreaks_respiratory_meta.csv',low_memory=False),on='unique_id')
old=pd.read_csv(R+'respiratory/data/legacy_respiratory_outbreaks.csv')
new=pd.concat([new,feats(new)],axis=1); old=pd.concat([old,feats(old)],axis=1)
keep=['unique_id','disease','event','location','start_date','end_date','duration','entropy','PE','skewness','kurtosis']
new[keep+['source','geo_level','holdout','truncated','season']].to_csv('new_feats.csv',index=False)
old[keep].to_csv('old_feats.csv',index=False)
print(new.groupby(['disease','event'])[['entropy','PE','skewness','kurtosis','duration']].median().round(2))
print(old.groupby(['disease','event'])[['entropy','PE','skewness','kurtosis','duration']].median().round(2))
