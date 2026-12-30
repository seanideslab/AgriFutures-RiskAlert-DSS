"""乙：逐日實際買賣價差（持有契約、結算前五分鐘）。"""
import io,glob
s=open('/tmp/w/ext_test.py').read(); s=s[:s.index('row=[]')]; exec(s); src=open('/tmp/w/ntest.py').read(); exec(src[src.index('def boot'):src.index("if __name__")])
H={}; ST={}
for i in I:
    o=P[i].loc[W:]; h={}
    for t in o.index:
        x=open(f'/tmp/w/dbn3/{i}_{t.date()}.csv').read()
        if x.startswith('ERR') or x.count('\n')<2: continue
        q=pd.read_csv(io.StringIO(x)); w=(q.ask_px_00-q.bid_px_00); w=w[(q.ask_px_00>0)&(q.bid_px_00>0)&(w>0)&(w<.2*q.ask_px_00)]
        if len(w): h[t]=w.median()/2
    h=pd.Series(h).reindex(o.index); miss=h.isna().mean(); j=(o.dP.abs()/o.sigma_price.shift(1)>3); fr=j|j.shift(1,fill_value=False)|j.shift(2,fill_value=False)
    a=float(core.sc.loc[i,'SpreadCost']); H[i]=h.ffill().bfill(); y={k:round(v/a,2) for k,v in h.groupby(h.index.year).median().items()}
    print(f"{i:8s} assumed {a} median {h.median():.4g} ratio {h.median()/a:.2f} p95 {h.quantile(.95):.4g} by year/assumed {y} stress n {int(fr.sum())} stress {h[fr].median():.4g} vs rest {h[~fr].median():.4g} ratio {h[fr].median()/h[~fr].median():.2f} missing {miss:.3f}")
def real(res):
    out={}
    for i,r in res.items():
        r=r.copy(); c=(H[i].reindex(r.index)*core.cfg.loc[i,'Pointsize']+core.cfg.loc[i,'PerBlock']).fillna(core.cost_per_contract(i)); r['cost']=(r.trade_qty+r.roll_qty)*c; r['net']=(r.gross-r.cost)/core.K; out[i]=r
    return out
d2={k:real(v) for k,v in d.items()}
for lab,q in(('assumed',d),('measured',d2)):
    D=pd.DataFrame({k:E.portfolio(r).loc[W:] for k,r in q.items()}); print(lab,{k:'ES %.3f ret %.2f cost %.3f'%(100*V.es95(D[k]),D[k].mean()*25600,sum(q[k][i].cost.loc[W:].sum() for i in I)/6/core.K/len(D)*25600) for k in D}); boot(D,PAIRS)
