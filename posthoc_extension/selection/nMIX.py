"""延伸期 ES95/s.d.：2025 年停用造成的跨年混合占多少。"""
import numpy as np,pandas as pd
D=pd.read_csv('/tmp/w/selD_oldx.csv',index_col=0,parse_dates=True).dropna(); es=lambda x:np.sort(-x)[::-1][:int(np.ceil(.05*len(x)))].mean(); r=lambda x:es(x)/x.std(ddof=1); y=D.index.year
k=int(np.ceil(len(D)/20))
def bs(M,f,n=2000):
    g=np.random.default_rng(5); T=len(M); K=int(np.ceil(T/20)); v=M.values; return np.quantile([f(v[(g.integers(0,T-19,K)[:,None]+np.arange(20)).ravel()[:T]]) for _ in range(n)],[.025,.975])
for c in D:
    x=D[c]; z=x.copy()
    for Y in set(y): z[y==Y]=x[y==Y]/x[y==Y].std()
    print('%-6s all %.2f ex2025 %.2f | %s | year-standardized %.2f | vol %s'%(c,r(x),r(x[y!=2025]),{Y:round(r(x[y==Y]),2) for Y in sorted(set(y))},r(z),{Y:round(x[y==Y].std()*1600,2) for Y in sorted(set(y))}))
for nm,M in(('all',D),('ex2025',D[y!=2025])):
    for a,b in(('capR','B3R'),('ruleR','B3R')):
        f=lambda v:r(pd.Series(v[:,0]))-r(pd.Series(v[:,1])); m=M[[a,b]]; print(nm,a,'-',b,'%.3f [%.3f, %.3f]'%(f(m.values),*bs(m,f,2000)))
