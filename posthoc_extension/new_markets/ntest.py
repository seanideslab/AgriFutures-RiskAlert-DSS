"""rules_new_markets：八種新商品 2008–2024Q1（ROOT 可換成延伸版）。"""
import sys,os,pickle; R=os.environ.get('NR','/tmp/w/newrepo'); sys.path[:0]=[R+'/src']
import numpy as np,pandas as pd,core,experiment as E,evaluation as V
from concurrent.futures import ProcessPoolExecutor as X
I=core.INST; LAST=int(os.environ.get('LAST','2024')); E.LAST=LAST; END=os.environ.get('END','2024-03-28')
def bi(i): return core.build_instrument(i)
with X(8) as e: P=dict(zip(I,e.map(bi,I)))
for i in I: P[i]['label_available_date']=pd.to_datetime(P[i].label_available_date)
pr=E.fit_predict(P,core.FEATS,'logit','x'); pF=E.fit_predict(P,['abs_fc'],'logit','x')
by={i:pr[pr.instrument==i].set_index('date').p for i in I}; bf={i:pF[pF.instrument==i].set_index('date').p for i in I}
F={i:P[i].abs_fc.where(by[i].reindex(P[i].index).notna()) for i in I}; Ys=range(2008,LAST+1)
def b0y(Y): return E.summarize(E.run_policy(P,by,{},False,(2005,Y-1),fixed_mult={y:1. for y in range(2005,Y)})[0])
def sel(a): k,Y,bv=a; b=E.select(P,by if k=='B3' else F,Y,True,bv,[],'x'); return k,Y,b
def capv(a):
    Y,v=a; lo,hi=1.,20.
    for _ in range(14):
        c=(lo+hi)/2; r=E.portfolio(capres(c,(2005,Y-1))); 
        if r.std()*16>v: hi=c
        else: lo=c
    return Y,(lo+hi)/2
def resim(paths,yr,PP=None):
    out={}; PP=PP or P
    for i in I:
        o=PP[i]; n=o.index[(o.index.year>=yr[0])&(o.index.year<=yr[1])]; a=paths[i].reindex(n).fillna(1.); t=o.n0.copy(); t.loc[n]*=a
        s=core.simulate_positions(o[["dP","roll_today","valued","unscorable"]],t,i).loc[n].copy(); s['a']=a; s['unscorable']=o.unscorable; s['net']=(s.gross-s.cost)/core.K; out[i]=s
    return out
def capres(c,yr): return resim({i:(c/P[i].abs_fc).clip(upper=1).fillna(1) for i in I},yr)
def boot(D,pairs,B=2000,L=20):
    n=len(D); X_=D.values; c=list(D); g=np.random.default_rng(5); k=int(np.ceil(n*.05))
    f=lambda x:np.array([[V.es95(pd.Series(x[:,j]))*100,x[:,j].mean()*25600,V.es95(pd.Series(x[:,j]))/x[:,j].std(ddof=1)] for j in range(x.shape[1])])
    o=f(X_); st=g.integers(0,n-L+1,(B,int(np.ceil(n/L)))); b=np.array([f(X_[(s[:,None]+np.arange(L)).ravel()[:n]]) for s in st])
    for x,y in pairs:
        i,j=c.index(x),c.index(y); print(x,'-',y,*['%s %.3f [%.3f, %.3f]'%(m,o[i,q]-o[j,q],*np.quantile(b[:,i,q]-b[:,j,q],[.025,.975])) for q,m in enumerate(('ES95','ret','ES/sd'))],flush=True)
PAIRS=(('rule','B3'),('cap','B3'),('B3','B0'),('rule','cap'))
if __name__=='__main__':
    with X() as e:
        b0v=dict(zip(Ys,e.map(b0y,Ys))); r=list(e.map(sel,[(k,Y,b0v[Y]) for Y in Ys for k in('B3','rule')]))
        ch={k:{Y:(b and b[0]) for q,Y,b in r if q==k} for k in('B3','rule')}; vv={Y:(b[1]['vol'] if b else b0v[Y]['vol']) for q,Y,b in r if q=='B3'}
        caps=dict(e.map(capv,vv.items()))
    print('infeasible',{k:[Y for Y,c in v.items() if c is None] for k,v in ch.items()}); print('caps',{k:round(v,2) for k,v in caps.items()})
    T=(2008,LAST); cp=pd.Series(caps); A=dict(B0={i:pd.Series(1.,P[i].index) for i in I},cap={i:(P[i].index.year.to_series(index=P[i].index).map(cp)/P[i].abs_fc).clip(upper=1).fillna(1) for i in I})
    for k,S in(('B3',by),('rule',F)): q=E.run_policy(P,S,ch[k],True,T)[0]; A[k]={i:q[i].a for i in I}
    d={k:resim(v,T) for k,v in A.items()}; D=pd.DataFrame({k:E.portfolio(v) for k,v in d.items()}); D=D.loc[:END] if LAST==2024 else D
    pickle.dump((P,A,ch,caps,D,by,bf),open(os.environ.get('OUTP','/tmp/w/new_main.pkl'),'wb')); D.to_csv(os.environ.get('OUTP','/tmp/w/new_main.pkl')+'.csv')
    def tab(D,a,b):
        for k in('B0','B3','cap','rule'):
            x=D[k].loc[a:b]; print(k,'n',len(x),'ret %.2f vol %.2f ES95 %.3f ES/sd %.2f'%(x.mean()*25600,x.std()*1600,100*V.es95(x),V.es95(x)/x.std()),'cost %.2f'%(sum(d[k][i].cost.loc[a:b].sum() for i in I)/len(I)/core.K/len(x)*25600),'a %.2f'%np.mean([d[k][i].a.loc[a:b].mean() for i in I]),{i:round(100*V.es95(d[k][i].net.loc[a:b].dropna()),2) for i in I},flush=True)
    tab(D,'2008',END); 
    if LAST>2024: print('EXT'); tab(D,'2024-04-01',END); D=D.loc['2024-04-01':]; W0='2024-04-01'
    else: W0='2008'
    # forecast skill
    ev={Y:np.concatenate([P[i].y[(P[i].label_available_date<pd.Timestamp(f'{Y}-01-01'))].dropna() for i in I]).mean() for Y in Ys}
    J=pd.concat([pd.DataFrame({'y':P[i].y,'a':by[i].reindex(P[i].index),'f':bf[i].reindex(P[i].index),'v':P[i].valid,'inst':i}).loc[W0:END].dropna() for i in I]); J=J[J.v==1]; J['h']=[ev[t.year] for t in J.index]
    bs=lambda c,q=J:((q[c]-q.y)**2).mean(); print('n',len(J),'rate %.4f'%J.y.mean(),'skill15 %.2f skillF %.2f'%tuple(100*(1-bs(c)/bs('h')) for c in 'af'),{i:tuple(round(100*(1-bs(c,q)/bs('h',q)),1) for c in 'af') for i,q in J.groupby('inst')})
    G=J.assign(u=(J.a-J.y)**2-(J.f-J.y)**2,k=1).groupby(level=0)[['u','k']].sum().values; n=len(G); g=np.random.default_rng(5); st=g.integers(0,n-19,(2000,int(np.ceil(n/20)))); B=[(lambda z:z[0]/z[1])(G[(q[:,None]+np.arange(20)).ravel()[:n]].sum(0)) for q in st]; print('Brier 15-F %.4f [%.4f, %.4f]'%(G[:,0].sum()/G[:,1].sum(),*np.quantile(B,[.025,.975])))
    boot(D,PAIRS)
