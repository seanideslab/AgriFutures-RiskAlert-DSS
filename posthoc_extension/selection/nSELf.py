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
for k in S:
    for Y in YY:
        L,b0s,b0r=Q[k][Y]; ok=[z['a_mean']>=.5 for _,z,_ in L]; loss=[b0s['ann']-z['ann'] for _,z,_ in L]
        def lo(mask): j=[i for i in range(len(L)) if mask[i]]; return min(j,key=lambda i:L[i][1]['es95']) if j else None
        pick[k,'R',Y]=lo([a and l<=.01 for a,l in zip(ok,loss)]); pick[k,'N',Y]=lo(ok); pick[k,'V',Y]=min(range(len(L)),key=lambda i:abs(L[i][1]['vol']-.5*b0s['vol']))
        M_=np.column_stack([b0r.values]+[r.reindex(b0r.index).values for *_,r in L]); n=len(M_); c=0
        for _ in range(500):
            st=g.integers(0,n-19,int(np.ceil(n/20))); mu=np.nanmean(M_[(st[:,None]+np.arange(20)).ravel()[:n]],0)*256; c+=not any(a and mu[0]-mu[i+1]<=.01 for i,a in enumerate(ok))
        pick[k,'p',Y]=c/500; pick[k,'gap',Y]=100*min([l for l,a in zip(loss,ok) if a] or [np.nan]); pick[k,'dist',Y]=[round(100*l,2) for l in loss]
    for u in 'RNV':
        hist={}
        if m=='newx':                       # 狀態自 2008 年延續，與表 B.15 一致
            for Y,(L0,z0,_) in pickle.load(open(f'/tmp/w/sel_new_{k}.pkl','rb')).items():
                if Y<2024:
                    ok0=[j for j,x in enumerate(L0) if x[1]['a_mean']>=.5]; R0=[j for j in ok0 if z0['ann']-L0[j][1]['ann']<=.01]; f0=lambda s_:min(s_,key=lambda j:L0[j][1]['es95']) if s_ else None
                    j0=f0(R0) if u=='R' else f0(ok0) if u=='N' else min(range(len(L0)),key=lambda j:abs(L0[j][1]['vol']-.5*z0['vol'])); hist[Y]=None if j0 is None else L0[j0][0]
        T_=(2008,2026) if m=='newx' else YR
        q=E.run_policy(P,S[k],{**hist,**{Y:(None if pick[k,u,Y] is None else Q[k][Y][0][pick[k,u,Y]][0]) for Y in YY}},True,T_)[0]; res[k+u]=capR({i:q[i].a for i in I},T_)
    print(m,k,'off(R)',[Y for Y in YY if pick[k,'R',Y] is None],'off(N)',[Y for Y in YY if pick[k,'N',Y] is None]); print('  P(no feasible)',{Y:pick[k,'p',Y] for Y in YY}); print('  smallest loss pp',{Y:round(pick[k,'gap',Y],2) for Y in YY})
def capv2(Y):
    v=.5*Q['B3'][Y][1]['vol']; lo_,hi=1.,20.
    for _ in range(12):
        c=(lo_+hi)/2; pp={i:(c/P[i].abs_fc).clip(upper=1).fillna(1) for i in I}
        o=E.portfolio(capR(pp,(2005,Y-1))); lo_,hi=(lo_,c) if o.std()*16>v else (c,hi)
    return Y,(lo_+hi)/2
from concurrent.futures import ProcessPoolExecutor as X
with X(2) as e: cv=dict(e.map(capv2,YY))
print('capV',{k:round(v,2) for k,v in cv.items()}); cp=pd.Series(cv); res['capV']=capR({i:(P[i].index.year.to_series(index=P[i].index).map(cp)/P[i].abs_fc).clip(upper=1).fillna(1) for i in I},YR)
one={i:pd.Series(1.,P[i].index) for i in I}; res['B0']=capR(one,YR)
G=pd.DataFrame({k:E.portfolio(v) for k,v in res.items()}); old=pd.read_csv({'old':'old_main.pkl.csv','new':'new_main.pkl.csv','oldx':'ext_daily.csv','newx':'new_ext.pkl.csv'}[m],index_col=0,parse_dates=True); G['capR']=old.cap.reindex(G.index); G=G.loc[W0:EN]; G.to_csv(f'/tmp/w/selE_{m}.csv')
for k in G: x=G[k].dropna(); print('%-6s ES %.3f vol %.2f r %.2f ret %.2f a %s'%(k,100*V.es95(x),x.std()*1600,V.es95(x)/x.std(),x.mean()*25600,'%.2f'%np.mean([res[k][i].a.loc[W0:EN].mean() for i in I]) if k in res else ''))
boot(G.dropna(),(('B3N','B3R'),('ruleN','ruleR'),('FN','FR'),('B3V','B3R'),('ruleV','ruleR'),('ruleR','B3R'),('ruleN','B3N'),('FN','B3N'),('ruleV','B3V'),('FV','B3V'),('capV','B3V'),('capV','capR')))
