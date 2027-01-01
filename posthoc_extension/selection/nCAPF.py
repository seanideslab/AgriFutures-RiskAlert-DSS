"""以存好的候選結果套用三種選擇規則並重模擬：python nSELe.py old|oldx|new|newx"""
import sys,os,pickle,warnings; warnings.filterwarnings('ignore'); m=sys.argv[1]; X_=m.endswith('x'); base=m.rstrip('x')
src=open('/tmp/w/ntest.py').read().split("if __name__=='__main__':")[0]
if m=='oldx':
    s=open('/tmp/w/ext_test.py').read(); exec(s[:s.index('b0v=')]); exec(src[src.index('def capv'):src.index('PAIRS=')]); pF=E.fit_predict(P,['abs_fc'],'logit','x'); bf={i:pF[pF.instrument==i].set_index('date').p for i in I}; YR=(2024,2026); W0='2024-04-01'; EN='2026-12-31'
else:
    os.environ.update({'old':{'NR':'/tmp/w/realrepo'},'new':{'NR':'/tmp/w/newrepo'},'newx':{'NR':'/tmp/w/newrepo2','LAST':'2026','END':'2026-12-28'}}[m]); exec(src)
    P,A,ch,caps,D,by,bf=pickle.load(open(f'/tmp/w/{dict(new="new_main",old="old_main",newx="new_ext")[m]}.pkl','rb')); F={i:P[i].abs_fc.where(by[i].reindex(P[i].index).notna()) for i in I}; YR=(2024,2026) if X_ else (2008,2024); W0='2024-04-01' if X_ else '2008'; EN=END
S=dict(B3=by,rule=F,F=bf); Q={k:pickle.load(open(f'/tmp/w/sel_{m}_{k}.pkl','rb')) for k in S}; YY=range(YR[0],YR[1]+1); g=np.random.default_rng(5); pick={}; res={}
def capR(paths,yr):
    out={}
    for i in I:
        o=P[i]; n=o.index[(o.index.year>=yr[0])&(o.index.year<=yr[1])]; t=o.n0.copy(); t.loc[n]*=paths[i].reindex(n).fillna(1.); s=core.simulate_positions(o[["dP","roll_today","valued","unscorable"]],t,i).loc[n].copy(); s['unscorable']=o.unscorable; s['a']=paths[i].reindex(n); s['net']=(s.gross-s.cost)/core.K; out[i]=s
    return out
fr=float(sys.argv[2])
def capv2(Y):
    v=fr*Q['B3'][Y][1]['vol']; lo_,hi=1.,20.
    for _ in range(12):
        c=(lo_+hi)/2; pp={i:(c/P[i].abs_fc).clip(upper=1).fillna(1) for i in I}
        o=E.portfolio(capR(pp,(2005,Y-1))); lo_,hi=(lo_,c) if o.std()*16>v else (c,hi)
    return Y,(lo_+hi)/2
from concurrent.futures import ProcessPoolExecutor as X
with X(1) as e: cv=dict(e.map(capv2,YY))
print('capV',{k:round(v,2) for k,v in cv.items()}); cp=pd.Series(cv); res['capV']=capR({i:(P[i].index.year.to_series(index=P[i].index).map(cp)/P[i].abs_fc).clip(upper=1).fillna(1) for i in I},YR)

x=E.portfolio(res['capV']).loc[W0:EN].dropna(); x.to_csv(f'/tmp/w/capf_{m}_{fr}.csv'); print(m,fr,'ES %.3f vol %.2f r %.2f'%(100*V.es95(x),x.std()*1600,V.es95(x)/x.std()))

if fr==.5:
    st={k:v for k,v in res.items()}; cost=100*256*np.mean([res['capV'][i].cost.loc[W0:EN].mean()/core.K for i in I]); mu=np.mean([res['capV'][i].a.loc[W0:EN].mean() for i in I])
    D0=pd.read_csv(f'/tmp/w/sel{"E" if m=="newx" else "D"}_{m}.csv',index_col=0,parse_dates=True); Z=D0[['capR','B3R','B0']].join(x.rename('capV')).dropna(); r_=np.random.default_rng(5); n=len(Z); z=Z.values; K_=int(np.ceil(n/20)); bi=[(r_.integers(0,n-19,K_)[:,None]+np.arange(20)).ravel()[:n] for _ in range(2000)]
    f=lambda a,b:25600*(a.mean()-b.mean()*a.std()/b.std())
    for k in('capR','B3R','capV'):
        j=list(Z).index(k); cs=Z[k].cumsum(); dd=100*(cs.cummax().clip(lower=0)-cs).max(); q=np.quantile([f(z[i,j],z[i,2]) for i in bi],[.025,.975]); print(m,k,'DD %.2f ret-eq %.3f [%.3f, %.3f] ret %.3f sharpe %.3f'%(dd,f(z[:,j],z[:,2]),*q,25600*Z[k].mean(),16*Z[k].mean()/Z[k].std()))
    print(m,'cost %.3f mult %.3f max gap to stored %.1e'%(cost,mu,(x-D0.capV.reindex(x.index)).abs().max()))
    if m=='oldx':
        for a,b in(('2024-04','2024-12'),('2025','2025'),('2026','2026')): print(a,'%.3f'%(100*V.es95(x.loc[a:b])))
