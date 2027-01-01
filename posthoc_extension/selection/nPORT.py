"""Portfolio-level objective (readings fixed before the run):
multiplier m = logistic(w'x) per commodity-day; w minimises the portfolio's ES95 in the training period (equal-weight, net shadow returns,
Rockafellar-Uryasev ES) with portfolio volatility held at half the base strategy's; refit every January on matured data; ridge 1e-4 (1e-2 as a check).
Inputs: (a) |F|, log|F|; (b) 15 features, log sigma0, log|F|. Evaluated in the trading engine with costs.
Reading: if (b) has ES95 and ES95/s.d. no lower than (a) (CI includes or exceeds 0), the finding does not come from the commodity-level target;
if (b) is clearly lower, the paper must say that the other features help once the objective is the portfolio's.
python nPORT.py old|new|oldx|newx"""
import sys
s=open('/tmp/w/nSELe.py').read(); exec(s[:s.index("for k in S:")])
from scipy.optimize import minimize
RG=float(sys.argv[2]) if len(sys.argv)>2 else 1e-4
def pan(i):
    o=P[i]; d=pd.DataFrame({f:o[f] for f in core.FEATS}); d['ls']=np.log(o.sigma0); d['lf']=np.log(o.abs_fc.clip(lower=.25)); d['y']=o.r0.shift(-2)*100; d['av']=pd.Series(o.index,o.index).shift(-2); d['ok']=(o.valid==1)&d.notna().all(axis=1); return d
T={i:pan(i) for i in I}; C={'pF':['abs_fc','lf'],'p15':core.FEATS+['ls','lf']}; path={k:{i:pd.Series(np.nan,P[i].index) for i in I} for k in C}; fitv={}
for Y in YY:
    cut=pd.Timestamp(f'{Y}-01-01'); tr={i:T[i][T[i].ok&(T[i].av<cut)] for i in I}; dt=sorted(set().union(*[t.index for t in tr.values()])); ix=pd.Series(range(len(dt)),dt); N=len(dt)
    row=np.concatenate([ix.reindex(tr[i].index).values for i in I]); y=np.concatenate([tr[i].y.values for i in I])/len(I); base=np.bincount(row,y,N); tg=.5*base.std()
    for k,cols in C.items():
        A=pd.concat([tr[i][cols] for i in I]); lo,hi=A.quantile(.01),A.quantile(.99); A=A.clip(lo,hi,axis=1); mu,sd=A.mean(),A.std().replace(0,1); X=np.c_[np.ones(len(A)),((A-mu)/sd).values]; K=X.shape[1]; h=.02*base.std()
        def f(w):
            m=1/(1+np.exp(-np.clip(X@w[:K],-30,30))); p=np.bincount(row,m*y,N); q=w[K]; u=(-p-q)/h; sp=h*np.logaddexp(0,u); es=q+sp.mean()/.05; g=1/(1+np.exp(-np.clip(u,-50,50)))
            v=p.std(); pen=20*(v/tg-1)**2; dp=-g/(.05*N)/tg+40*(v/tg-1)/tg*(p-p.mean())/(N*v); gw=X.T@(dp[row]*y*m*(1-m))
            return es/tg+pen+RG*(w[1:K]@w[1:K]),np.r_[gw+2*RG*np.r_[0,w[1:K]],(1-g.sum()/(.05*N))/tg]
        w0=np.zeros(K+1); w0[K]=.5*np.quantile(-base,.95); best=minimize(f,w0,jac=True,method='L-BFGS-B',options=dict(maxiter=500)); w=best.x; fitv[k,Y]=best.fun
        for i in I:
            te=T[i][(T[i].index.year==Y)]; Z=np.c_[np.ones(len(te)),((te[cols].clip(lo,hi,axis=1)-mu)/sd).fillna(0).values]; path[k][i].loc[te.index]=1/(1+np.exp(-np.clip(Z@w[:K],-30,30)))
for k in C: res[k]=capR(path[k],YR)
D0=pd.read_csv(f'/tmp/w/sel{"E" if m=="newx" else "D"}_{m}.csv',index_col=0,parse_dates=True); G=pd.DataFrame({k:E.portfolio(res[k]) for k in C}).loc[W0:EN]; G=G.join(D0[['capV','B3R','FR','B0']]).dropna(); G.to_csv(f'/tmp/w/port_{m}_{RG:g}.csv')
print(m,'train obj',{k:round(np.mean([fitv[k,Y] for Y in YY]),3) for k in C})
for k in C: print(k,'rho with |F|',round(np.mean([path[k][i].loc[W0:EN].corr(P[i].abs_fc.loc[W0:EN],method='spearman') for i in I]),3),'mean mult',round(np.mean([path[k][i].loc[W0:EN].mean() for i in I]),3),'cost %',round(100*256*np.mean([res[k][i].cost.loc[W0:EN].mean()/core.K for i in I]),2))
for k in G: x=G[k]; print('%-5s ES %.3f vol %.2f r %.3f ret %.2f'%(k,100*V.es95(x),x.std()*1600,V.es95(x)/x.std(),x.mean()*25600))
boot(G,(('p15','pF'),('p15','capV'),('pF','capV'),('p15','B3R'),('pF','B3R')))
