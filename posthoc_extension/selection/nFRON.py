import numpy as np,pandas as pd
rd=lambda f:pd.read_csv(f,index_col=0,parse_dates=True)
T=(.3,.4,.5,.6,.7,.8); G={}
for m in('old','oldx','new','newx'):
    d=rd(f"sel{'E' if m=='newx' else 'D'}_{m}.csv")[['B3R','FR','B0']]
    for t in T: d[t]=rd(f'capf_{m}_{t}.csv').iloc[:,0].reindex(d.index)
    G[m]=d
mix=lambda a,b:(a*6).add(b*8,fill_value=0)/14
G['14']=mix(G['old'],G['new']); G['14x']=mix(G['oldx'],G['newx'])
es=lambda x:np.sort(-x)[::-1][:max(1,int(np.ceil(.05*len(x))))].mean()*100
for m,D in G.items():
    z=D.dropna(); c=list(z); z=z.values; n=len(z); r=np.random.default_rng(5); K=int(np.ceil(n/20))
    f=lambda z:np.array([[es(z[:,j]),1600*z[:,j].std(ddof=1),es(z[:,j])/100/z[:,j].std(ddof=1)] for j in range(z.shape[1])])
    o=f(z); B=np.array([f(z[(r.integers(0,n-19,K)[:,None]+np.arange(20)).ravel()[:n]]) for _ in range(2000)])
    print('==',m,n,'alert ES %.3f vol %.2f r %.2f | single %.3f %.2f %.2f | B0 %.3f %.2f %.2f'%(*o[0],*o[1],*o[2]))
    vs=[o[c.index(t),1] for t in T]; eq=np.interp(o[0,1],vs,[o[c.index(t),0] for t in T]); print('  cap ES at alert vol %.3f at target share %.2f'%(eq,np.interp(o[0,1],vs,T)))
    be=np.array([np.interp(b[0,1],b[3:,1],b[3:,0])-b[0,0] for b in B]); print('  cap-alert at equal vol (ES pp) %+.3f [%.3f, %.3f]'%(eq-o[0,0],*np.quantile(be,[.025,.975])))
    for t in T:
        j=c.index(t); q=lambda k:np.quantile(B[:,j,k]-B[:,0,k],[.025,.975]); print('  ',t,'ES %.3f vol %.2f r %.2f'%tuple(o[j]),'dES %+.3f [%.3f, %.3f]'%(o[j,0]-o[0,0],*q(0)),'dr %+.3f [%.3f, %.3f]'%(o[j,2]-o[0,2],*q(2)))
