import re,numpy as np,pandas as pd
g=lambda m:pd.read_csv(f'selD_{m}.csv',index_col=0,parse_dates=True)
es=lambda x:-np.sort(x)[:max(1,int(np.ceil(.05*len(x))))].mean()
def run(o,n,nm):
    G=(6*g(o)+8*g(n))/14; G=G.dropna(); r=np.random.default_rng(5); T=len(G); k=int(np.ceil(T/20))
    ix=[(r.integers(0,T-19,k)[:,None]+np.arange(20)).ravel()[:T] for _ in range(2000)]
    print(nm,T,{c:round(100*es(G[c].values),3) for c in G})
    for a,b in(('capR','B3R'),('capV','B3R'),('capV','B3V'),('ruleV','B3V'),('ruleN','B3N'),('FN','B3N'),('FV','B3V'),('capV','capR')):
        x,y=G[a].values,G[b].values; f=lambda i:(100*(es(x[i])-es(y[i])),es(x[i])/x[i].std()-es(y[i])/y[i].std()); B=np.array([f(i) for i in ix]); o_=f(np.arange(T)); q=np.quantile(B,[.025,.975],axis=0)
        print(a,'-',b,*['%.3f [%.3f, %.3f]'%(o_[j],*q[:,j]) for j in(0,1)])
run('old','new','14 main'); run('oldx','newx','14 ext')
P=[]
for m in('old','oldx','new','newx'):
    for l in open(f'sele_{m}.log'):
        if 'P(no' in l: P.append((m,eval(l.split(')',1)[1]))) 
v=np.array([x for _,d in P for x in d.values()]); print(len(v),((v>.05)&(v<.95)).sum(), {m:(round(min(min(d.values()) for k,d in P if k==m),3),max(max(d.values()) for k,d in P if k==m)) for m in('old','oldx','new','newx')},'new/ext in band',sum(.05<x<.95 for m,d in P if m!='old' for x in d.values()),sum(len(d) for m,d in P if m!='old'))
