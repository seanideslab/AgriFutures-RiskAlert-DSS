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
for k in('B3','F'):
    for Y in YY:
        L,b0s,b0r=Q[k][Y]; j=[i for i,(_,z,_r) in enumerate(L) if z['a_mean']>=.5 and b0s['ann']-z['ann']<=.01]; pick[k,Y]=min(j,key=lambda i:L[i][1]['es95']) if j else None
    q=E.run_policy(P,S[k],{Y:(None if pick[k,Y] is None else Q[k][Y][0][pick[k,Y]][0]) for Y in YY},True,YR)[0]; res[k]=capR({i:q[i].a for i in I},YR)
def capv2(Y):
    v=.5*Q['B3'][Y][1]['vol']; lo_,hi=1.,20.
    for _ in range(12):
        c=(lo_+hi)/2; pp={i:(c/P[i].abs_fc).clip(upper=1).fillna(1) for i in I}
        o=E.portfolio(capR(pp,(2005,Y-1))); lo_,hi=(lo_,c) if o.std()*16>v else (c,hi)
    return Y,(lo_+hi)/2
from concurrent.futures import ProcessPoolExecutor as X
with X(2) as e: cv=dict(e.map(capv2,YY))
print('capV',{k:round(v,2) for k,v in cv.items()}); cp=pd.Series(cv); res['capV']=capR({i:(P[i].index.year.to_series(index=P[i].index).map(cp)/P[i].abs_fc).clip(upper=1).fillna(1) for i in I},YR)
res['B0']=capR({i:pd.Series(1.,P[i].index) for i in I},YR)
port=pd.DataFrame({k:E.portfolio(v) for k,v in res.items()}).loc[W0:EN]
net={k:pd.DataFrame({i:v[i].net.where(~v[i].unscorable.astype(bool)) if v[i].unscorable.notna().all() else v[i].net for i in I}).loc[W0:EN] for k,v in res.items()}
pickle.dump((port,net),open(f'/tmp/w/met_{m}.pkl','wb'))
old=pd.read_csv(f'/tmp/w/sel{"E" if m=="newx" else "D"}_{m}.csv',index_col=0,parse_dates=True)
print(m,'gap',{a:float((port[a]-old[b].reindex(port.index)).abs().max()) for a,b in(('B3','B3R'),('F','FR'),('B0','B0'))},'mean-of-net gap',{k:float((net[k].mean(axis=1)-port[k]).abs().max()) for k in res},len(port))
