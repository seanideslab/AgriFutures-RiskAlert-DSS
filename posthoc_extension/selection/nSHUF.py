"""Shuffle of the alert's multiplier within commodity x year x |F| quintile, daily returns kept: python nSHUF.py old|new draws seed
then python nSHUF.py old|new sum. Gap = mean placebo ES95 - actual; share = gap / (B0 - actual), before and after costs;
date uncertainty of the share: 20-day block bootstrap of dates applied jointly to actual, B0 and 200 placebo paths."""
import os,sys,pickle,glob,time
import numpy as np,pandas as pd
m=sys.argv[1]; es=lambda x:np.sort(-x,axis=0)[::-1][:max(1,int(np.ceil(.05*len(x))))].mean(0)*100
if sys.argv[2]!='sum':
    os.environ['NR']={'old':'/tmp/w/realrepo','new':'/tmp/w/newrepo'}[m]; exec(open('/tmp/w/ntest.py').read().split("if __name__=='__main__':")[0])
    P,A,ch,caps,D,by,bf=pickle.load(open(f'/tmp/w/{m}_main.pkl','rb')); T=(2008,2024); g=np.random.default_rng(int(sys.argv[3]))
    if not A: raise SystemExit('no paths')
    idx={i:P[i].loc['2008':'2024'].index for i in I}; grp={}
    for i in I:
        f=P[i].abs_fc.loc[idx[i]]; c=(f.groupby(idx[i].year).transform(lambda s:pd.qcut(s.rank(method='first'),5,labels=False))+10*idx[i].year).values; grp[i]=[np.where(c==u)[0] for u in np.unique(c)]
    def sim(paths):
        r=resim(paths,T); return [E.portfolio({i:x.assign(net=x.gross/core.K) for i,x in r.items()}).loc[:END],E.portfolio(r).loc[:END]]
    base={i:A['B3'][i].reindex(idx[i]).fillna(1).values for i in I}; a=sim({i:pd.Series(base[i],idx[i]) for i in I}); b=sim({i:pd.Series(1.,idx[i]) for i in I}); G,N=[],[]; t0=time.time()
    for k in range(int(sys.argv[2])):
        q={}
        for i in I:
            v=base[i].copy()
            for z in grp[i]: v[z]=v[g.permutation(z)]
            q[i]=pd.Series(v,idx[i])
        x=sim(q); G.append(x[0].values); N.append(x[1].values)
    pickle.dump((a[0].index,[y.values for y in a],[y.values for y in b],np.array(G,'f4').T,np.array(N,'f4').T),open(f'/tmp/w/shuf_{m}_{sys.argv[3]}.pkl','wb')); print(m,sys.argv[2:],'%.2fs/draw'%((time.time()-t0)/int(sys.argv[2])),'actual',[round(float(es(y.values)),4) for y in a],'B0',[round(float(es(y.values)),4) for y in b])
else:
    Q=[pickle.load(open(f,'rb')) for f in sorted(glob.glob(f'/tmp/w/shuf_{m}_[0-9]*.pkl'))]; n=len(Q[0][0]); K=int(np.ceil(n/20))
    for j,nm in((0,'before costs'),(1,'after costs')):
        a,b=Q[0][1][j],Q[0][2][j]; X=np.hstack([q[3+j] for q in Q]).astype(float); e=es(X); A_,B_=es(a),es(b); sh=(e-A_)/(B_-A_)
        r=np.random.default_rng(5); S=X[:,r.choice(X.shape[1],200,replace=False)]; bs=[]
        for _ in range(1000):
            t=(r.integers(0,n-19,K)[:,None]+np.arange(20)).ravel()[:n]; ea,eb,ep=es(a[t]),es(b[t]),es(S[t]).mean(); bs.append((ep-ea,(ep-ea)/(eb-ea)))
        q=np.quantile(bs,[.025,.975],axis=0)
        print(m,nm,'draws',X.shape[1],'actual %.4f B0 %.4f placebo mean %.4f [%.4f, %.4f] p(low) %.4f MCse %.5f'%(A_,B_,e.mean(),*np.quantile(e,[.025,.975]),(1+(e<=A_).sum())/(len(e)+1),e.std()/len(e)**.5),'gap %.4f share %.4f placebo-range [%.3f, %.3f]'%(e.mean()-A_,sh.mean(),*np.quantile(sh,[.025,.975])),'| bootstrap over dates: gap [%.4f, %.4f] share [%.3f, %.3f]'%(q[0,0],q[1,0],q[0,1],q[1,1]))
