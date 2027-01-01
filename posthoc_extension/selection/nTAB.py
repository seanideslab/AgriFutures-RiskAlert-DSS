import numpy as np,pandas as pd
def rd(m):
    d=pd.read_csv(f'selD_{m}.csv',index_col=0,parse_dates=True)
    if m=='newx': d=pd.read_csv('selE_newx.csv',index_col=0,parse_dates=True)
    for f in(.4,.6): d[f'c{f}']=pd.read_csv(f'capf_{m}_{f}.csv',index_col=0,parse_dates=True).iloc[:,0].reindex(d.index)
    for r in('0.0001','0.01'):
        try: q=pd.read_csv(f'port_{m}_{r}.csv',index_col=0,parse_dates=True)
        except FileNotFoundError: 
            if r!='0.0001': continue
            q=pd.read_csv(f'port_{m}.csv',index_col=0,parse_dates=True)
        d[['pF'+r,'p15'+r]]=q[['pF','p15']].reindex(d.index)
    return d
G={m:rd(m) for m in('old','oldx','new','newx')}
mix=lambda a,b:(a*6).add(b*8,fill_value=0)/14
G['14']=mix(G['old'],G['new']); G['14x']=mix(G['oldx'],G['newx'])
es=lambda x:np.sort(-x)[::-1][:max(1,int(np.ceil(.05*len(x))))].mean()*100; rt=lambda x:es(x)/100/x.std(ddof=1)
for m,D in G.items():
    print('==',m,len(D),' '.join(f'{c}:{es(D[c].dropna().values):.3f}/{1600*D[c].std():.2f}/{rt(D[c].dropna().values):.2f}' for c in('B3R','capR','c0.4','capV','c0.6','pF0.0001','p150.0001') if c in D))
    for a,b in(('capV','B3R'),('c0.4','B3R'),('c0.6','B3R'),('capV','capR'),('p150.0001','pF0.0001'),('p150.01','pF0.01')):
        if a not in D or b not in D: continue
        z=D[[a,b]].dropna().values; n=len(z); r=np.random.default_rng(5); K=int(np.ceil(n/20)); f=lambda z:(es(z[:,0])-es(z[:,1]),rt(z[:,0])-rt(z[:,1]),25600*(z[:,0].mean()-z[:,1].mean()))
        B=np.array([f(z[(r.integers(0,n-19,K)[:,None]+np.arange(20)).ravel()[:n]]) for _ in range(2000)]); q=np.quantile(B,[.025,.975],axis=0); o=f(z); print('  ',a,'-',b,*['%+.3f [%.3f, %.3f]'%(o[j],*q[:,j]) for j in range(3)])
