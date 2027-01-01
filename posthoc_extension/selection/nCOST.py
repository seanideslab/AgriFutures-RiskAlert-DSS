"""主樣本／新市場成本壓力：spread ×1,2,3 與 2024–2026 實測價差的月份平均。python nCOST.py old|new"""
import sys,io,glob
m=sys.argv[1]; s=open('/tmp/w/nSELe.py').read(); pre=s[:s.index('for k in S:\n')]; exec(pre)
def R(k):
    c={}
    for Y in YY:
        L,b0s,_=Q[k][Y]; j=[i for i,(_,z,_) in enumerate(L) if z['a_mean']>=.5 and b0s['ann']-z['ann']<=.01]; c[Y]=L[min(j,key=lambda i:L[i][1]['es95'])][0] if j else None
    q=E.run_policy(P,S[k],c,True,YR)[0]; return capR({i:q[i].a for i in I},YR)
res={'B0':capR({i:pd.Series(1.,P[i].index) for i in I},YR),'alert':R('B3'),'single':R('F'),'rule':R('rule')}
cl=open(f'/tmp/w/capf_{m}_0.5.log').read().split('\n')[0]; cv=eval(cl[cl.index('{'):]); cp=pd.Series(cv)
res['capV']=capR({i:(P[i].index.year.to_series(index=P[i].index).map(cp)/P[i].abs_fc).clip(upper=1).fillna(1) for i in I},YR)
H={}
if m=='old':
    for i in I:
        h={}
        for f in glob.glob(f'/tmp/w/dbn3/{i}_2*.csv'):
            x=open(f).read(); t=pd.Timestamp(f[-14:-4])
            if x.startswith('ERR') or x.count('\n')<2: continue
            q=pd.read_csv(io.StringIO(x)); w=q.ask_px_00-q.bid_px_00; w=w[(q.ask_px_00>0)&(q.bid_px_00>0)&(w>0)&(w<.2*q.ask_px_00)]
            if len(w): h[t]=w.median()/2
        h=pd.Series(h).sort_index(); a=float(core.sc.loc[i,'SpreadCost']); mm=h.groupby(h.index.month).mean(); H[i]=mm; print(i,'mean/assumed %.2f'%(h.mean()/a),{k:round(v/a,1) for k,v in mm.items()})
def sc_(r,i,mode):
    a=float(core.sc.loc[i,'SpreadCost']); ps=core.cfg.loc[i,'Pointsize']; pb=core.cfg.loc[i,'PerBlock']
    sp=pd.Series(r.index.month,r.index).map(H[i]).fillna(a) if mode=='q' else a*mode
    c=(r.trade_qty+r.roll_qty)*(sp*ps+pb); u=r.unscorable.fillna(False).astype(bool)
    c=c.where(~u,0.)+c.where(u,0.).shift(1).fillna(0.); q=r.copy(); q['net']=(r.gross-c)/core.K; q['cost']=c; return q
for mode in ([1,2,3,'q'] if m=='old' else [1,2,3]):
    d={k:{i:sc_(r[i],i,mode) for i in I} for k,r in res.items()}; D=pd.DataFrame({k:E.portfolio(v) for k,v in d.items()}).loc[W0:EN].dropna()
    print('==',m,mode,{k:'ES %.3f r %.2f ret %.2f cost %.2f'%(100*V.es95(D[k]),V.es95(D[k])/D[k].std(),25600*D[k].mean(),sum(d[k][i].cost.loc[W0:EN].sum() for i in I)/len(I)/core.K/len(D)*25600) for k in D},flush=True)
    boot(D,(('single','alert'),('capV','alert'),('rule','alert'),('alert','B0')))
