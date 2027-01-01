import numpy as np,pandas as pd
G='/home/user/seanideslab/agrifutures-riskalert-dss/posthoc/'
rd=lambda f:pd.read_csv(f,index_col=0,parse_dates=True)
a=rd(G+'outputs/daily_returns.csv'); z=rd(G+'outputs_checks2/fz_daily.csv'); p=rd('/tmp/w/port_old_0.0001.csv') if __import__('os').path.exists('/tmp/w/port_old_0.0001.csv') else rd('/tmp/w/port_old.csv'); L=lambda n:rd(G+f'outputs_checks/daily_lgbm_{n}.csv').iloc[:,0]
es=lambda x:np.sort(-x)[::-1][:max(1,int(np.ceil(.05*len(x))))].mean()*100
for nm,x,y in(('logit orig',a.B3,a.logit_F),('logit abs',a.abs_15,a.abs_F),('gbm abs',L('absolute'),L('absolute_F')),('gbm q95',L('q95'),L('q95_F')),('FZ 15+log',z.FZ_15_log,z.FZ_F),('FZ 15',z.FZ_15,z.FZ_F),('port',p.p15,p.pF)):
    d=pd.concat([x,y],axis=1).loc['2008':'2024-03-28'].dropna().values; n=len(d); r=np.random.default_rng(5); K=int(np.ceil(n/20)); f=lambda q:np.array([es(q[:,0])-es(q[:,1]),es(q[:,0])/100/q[:,0].std(ddof=1)-es(q[:,1])/100/q[:,1].std(ddof=1)])
    B=np.array([f(d[(r.integers(0,n-19,K)[:,None]+np.arange(20)).ravel()[:n]]) for _ in range(2000)]); o=f(d); q=np.quantile(B,[.025,.975],axis=0)
    print(nm,n,'%.3f(%.2f) %.3f(%.2f)'%(es(d[:,0]),1600*d[:,0].std(ddof=1),es(d[:,1]),1600*d[:,1].std(ddof=1)),*['%+.3f [%.3f, %.3f]'%(o[j],*q[:,j]) for j in(0,1)])
