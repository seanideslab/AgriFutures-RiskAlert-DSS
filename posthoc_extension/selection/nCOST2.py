"""主樣本套用 2024–2026 實測價差倍率：user = 小麥中位數 1.56 倍、可可壓力日 1.45 倍；month = 各市場各月份實測平均。"""
import sys
sys.argv=['x','old']; s=open('/tmp/w/nCOST.py').read(); exec(s[:s.index('def sc_')].replace("m=sys.argv[1]; s=","m='old'; s="))
sp=pd.read_csv('/tmp/w/realrepo/outputs/selected_params.csv'); sp=sp[sp.policy=='B2'].set_index('test_year')
pb2={Y:(dict(thL=sp.thL[Y],thR=sp.thR[Y],thP=sp.thP[Y],m=1) if Y in sp.index and bool(sp.feasible[Y]) else None) for Y in YY}
q=E.run_policy(P,by,pb2,False,YR)[0]; res['B2']=capR({i:q[i].a for i in I},YR)
st={}
for i in I:
    o=P[i]; j=o.dP.abs()/o.sigma_price.shift(1)>3; st[i]=(j|j.shift(1,fill_value=False)|j.shift(2,fill_value=False))
def sc_(r,i,mode):
    a=float(core.sc.loc[i,'SpreadCost']); ps=core.cfg.loc[i,'Pointsize']; pb=core.cfg.loc[i,'PerBlock']; x=pd.Series(a,r.index)
    if mode=='user':
        if i=='WHEAT': x*=1.56
        if i=='COCOA': x=x.where(~st[i].reindex(r.index).fillna(False),a*1.45)
    if mode=='month': x=pd.Series(r.index.month,r.index).map(H[i]).fillna(a)
    if mode=='p95' and i=='WHEAT': x=pd.Series(4.0,r.index)
    k=x*ps+pb; u=r.unscorable.fillna(False).astype(bool); f=lambda q:(lambda c:c.where(~u,0.)+c.where(u,0.).shift(1).fillna(0.))(q*k)
    z=r.copy(); z['ct']=f(r.trade_qty); z['cr']=f(r.roll_qty); z['cost']=z.ct+z.cr; z['net']=(r.gross-z.cost)/core.K; return z
yr=lambda d,c,k:sum(d[k][i][c].loc[W0:EN].sum() for i in I)/len(I)/core.K/4115*25600
for mode in('base','user','month','p95'):
    d={k:{i:sc_(r[i],i,mode) for i in I} for k,r in res.items()}; D=pd.DataFrame({k:E.portfolio(v) for k,v in d.items()}).loc[W0:EN].dropna()
    print('==',mode,len(D)); 
    for k in D: print('  %-7s ES %.3f r %.2f ret %.2f cost %.3f = trade %.3f + roll %.3f | wheat trade %.3f roll %.3f'%(k,100*V.es95(D[k]),V.es95(D[k])/D[k].std(),25600*D[k].mean(),yr(d,'cost',k),yr(d,'ct',k),yr(d,'cr',k),d[k]['WHEAT'].ct.loc[W0:EN].sum()/core.K/4115*25600,d[k]['WHEAT'].cr.loc[W0:EN].sum()/core.K/4115*25600),flush=True)
    if mode!='base': boot(D,(('single','alert'),('capV','alert'),('alert','B2')))
