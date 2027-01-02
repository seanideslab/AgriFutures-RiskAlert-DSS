import numpy as np,pandas as pd
es=lambda x:np.sort(-x)[::-1][:int(np.ceil(.05*len(x)))].mean(); r=lambda x:es(x)/x.std(ddof=1)
for m in('old','new','oldx','newx'):
    D=pd.read_csv(f"selD_{m}.csv",index_col=0,parse_dates=True)
    if m=='newx': D=pd.read_csv("selE_newx.csv",index_col=0,parse_dates=True)
    D['cap5']=pd.read_csv(f'capf_{m}_0.5.csv',index_col=0,parse_dates=True).iloc[:,0].reindex(D.index); D=D[['B0','B3R','B3N','FR','FN','FV','cap5']].dropna(); y=D.index.year
    for nm,M in(('all',D),('ex2009',D[y!=2009]),('ex2008-09',D[y>2009])) if m in('old','new') else (('all',D),):
        print('==',m,nm,len(M),' '.join('%s %.3f/%.2f'%(c,r(M[c].values),M[c].std()*1600) for c in M))
        v=M.values;c=list(M);n=len(v);g=np.random.default_rng(5);K=int(np.ceil(n/20)); R=np.array([[r(v[i][:,j]) for j in range(len(c))] for i in((g.integers(0,n-19,K)[:,None]+np.arange(20)).ravel()[:n] for _ in range(2000))])
        for a,b in(('FR','B3R'),('FN','B3R'),('FN','B3N'),('cap5','FR'),('cap5','FN'),('cap5','B3R'),('cap5','B3N'),('FN','FR')):
            d=R[:,c.index(a)]-R[:,c.index(b)]; print('   %s-%s %+.3f [%.3f, %.3f]'%(a,b,r(M[a].values)-r(M[b].values),*np.quantile(d,[.025,.975])))
    if m=='new': print({Y:{k:(round(r(D[k][y==Y].values),2),round(D[k][y==Y].std()*1600,2)) for k in('B0','B3R','FR','FN','cap5')} for Y in range(2008,2012)}); t=D.nsmallest(0,'FR'); 
    if m=='new':
        for k in('B3R','FR','FN','cap5'): x=D[k]; w=x.nsmallest(int(np.ceil(.05*len(x)))); print(k,'tail days by year share 2009',round((w.index.year==2009).mean(),3), 'ES contribution of 2009',round(w[w.index.year==2009].sum()/w.sum(),3),'kurt',round(x.kurt()+3,2))
