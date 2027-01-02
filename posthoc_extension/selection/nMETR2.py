import pickle,sys,numpy as np,pandas as pd
m=sys.argv[1]; port,net=pickle.load(open(f'met_{m}.pkl','rb')); K=['B0','B3','F','capV']; port=port[K].dropna()
def tail(x,a): # mean loss at or beyond the quantile, as in evaluation.es95
    l=-x; q=np.quantile(l,a); return l[l>=q].mean()
def mdd(x): c=np.concatenate([[0],np.cumsum(x)]); return (np.maximum.accumulate(c)-c).max()
def M(x):
    s=x.std(ddof=1); r=x.mean()*256; d=mdd(x); e5=tail(x,.95); e1=tail(x,.99); v=np.quantile(-x,.95)
    return np.array([r*100,s*1600,r/(s*16),d*100,r/d,v*100,e5*100,e1*100,v/s,e5/s,e1/s,tail(x-x.mean(),.95)/s,tail(x,.975)/s])
N=['ret','vol','Sharpe','MDD','Calmar','VaR95','ES95','ES99','VaR/s','ES95/s','ES99/s','ES95dm/s','ES97.5/s']
n=len(port); g=np.random.default_rng(5); k_=int(np.ceil(n/20)); BI=[(g.integers(0,n-19,k_)[:,None]+np.arange(20)).ravel()[:n] for _ in range(2000)]
def boot(V,fn): return np.array([[fn(V[i,j]) for j in range(V.shape[1])] for i in BI])
V=port.values; B=boot(V,M); T=np.array([M(V[:,j]) for j in range(4)])
print('==',m,n,'tail days',int(((-V[:,1])>=np.quantile(-V[:,1],.95)).sum()),'1%% days',int(((-V[:,1])>=np.quantile(-V[:,1],.99)).sum())); print(pd.DataFrame(T,K,N).round(3).to_string())
for a,b in((2,1),(3,1),(1,0),(3,2)):
    d=B[:,a]-B[:,b]; lo,hi=np.quantile(d,[.025,.975],axis=0); print(K[a],'-',K[b],' | '.join('%s %+.3f [%.3f, %.3f]%s'%(N[j],T[a,j]-T[b,j],lo[j],hi[j],'*' if lo[j]*hi[j]>0 else '') for j in(0,2,4,5,6,7,8,9,10,12)))
print('Sharpe CI',{K[j]:[round(T[j,2],2)]+list(np.quantile(B[:,j,2],[.025,.975]).round(2)) for j in range(4)})
R=lambda x:tail(x,.95)/x.std(ddof=1)
I=list(net['B0']); X={k:net[k].reindex(port.index) for k in K}; print('nan share',{i:round(float(X['B0'][i].isna().mean()),3) for i in I})
G={i:[i] for i in I}; gr=[i for i in I if i in('CORN','SOYBEAN','WHEAT','SOYMEAL','SOYOIL','REDWHEAT')]; G['grains&oilseeds']=gr; G['others']=[i for i in I if i not in gr]
for nm,L in G.items():
    W=np.column_stack([X[k][L].fillna(0).sum(axis=1)/len(L) for k in K]); r=[R(W[:,j]) for j in range(4)]; es=[100*tail(W[:,j],.95) for j in range(4)]; b=np.array([[R(W[i,j]) for j in(1,2,3)] for i in BI]); be=np.array([[tail(W[i,j],.95) for j in(1,2,3)] for i in BI])*100
    print('%-16s'%nm,'ratio',' '.join('%.2f'%x for x in r),'ES',' '.join('%.3f'%x for x in es),'| F-B3 %+.2f [%.2f, %.2f] cap-B3 %+.2f [%.2f, %.2f]'%(r[2]-r[1],*np.quantile(b[:,1]-b[:,0],[.025,.975]),r[3]-r[1],*np.quantile(b[:,2]-b[:,0],[.025,.975])),'| ES F-B3 %+.3f [%.3f, %.3f] cap-B3 %+.3f [%.3f, %.3f]'%(es[2]-es[1],*np.quantile(be[:,1]-be[:,0],[.025,.975]),es[3]-es[1],*np.quantile(be[:,2]-be[:,0],[.025,.975])))
