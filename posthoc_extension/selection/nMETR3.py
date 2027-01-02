import numpy as np,pandas as pd
def tail(x,a): l=-x; q=np.quantile(l,a); return l[l>=q].mean()
for m in('new','old'):
    D=pd.read_csv(f'selD_{m}.csv',index_col=0,parse_dates=True); D['cap']=pd.read_csv(f'capf_{m}_0.5.csv',index_col=0,parse_dates=True).iloc[:,0].reindex(D.index); D=D[['B3R','B3N','FR','FN','cap']].dropna(); y=D.index.year
    for nm,Z in(('all',D),('ex2009',D[y!=2009])):
        V=Z.values;c=list(Z);n=len(V);g=np.random.default_rng(5);K=int(np.ceil(n/20)); f=lambda x:np.array([tail(x,.99)*100,tail(x,.99)/x.std(ddof=1)])
        T={k:f(Z[k].values) for k in c}; B=np.array([[f(V[i,j]) for j in range(5)] for i in((g.integers(0,n-19,K)[:,None]+np.arange(20)).ravel()[:n] for _ in range(2000))])
        print(m,nm,{k:v.round(3).tolist() for k,v in T.items()})
        for a,b in(('FR','B3R'),('FN','B3N'),('FN','B3R'),('cap','B3N')):
            d=B[:,c.index(a)]-B[:,c.index(b)]; q=np.quantile(d,[.025,.975],axis=0); print('  ',a,b,*('%+.3f [%.3f, %.3f]'%(T[a][j]-T[b][j],q[0,j],q[1,j]) for j in(0,1)))
    w=D.FR.nsmallest(41 if m=='new' else 42); print('single worst 1% days in 2009:',(w.index.year==2009).sum(),len(w))
