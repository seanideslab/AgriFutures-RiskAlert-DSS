"""規則檔 extension_rules_2024_2026.md 的檢驗：真實逐契約結算價。"""
import sys,json,os; R=os.environ.get('EXT_ROOT','/tmp/w/realrepo'); sys.path[:0]=[R+'/live',R+'/src']
import numpy as np,pandas as pd,core,experiment as E,evaluation as V
I=E.INST; P={i:pd.read_csv(f'{R}/outputs/live/panel/{i}.csv',index_col=0,parse_dates=True,low_memory=False) for i in I}
for i in I: P[i]['label_available_date']=pd.to_datetime(P[i].label_available_date)
E.LAST=2026; pr=E.fit_predict(P,core.FEATS,'logit','x'); by={i:pr[pr.instrument==i].set_index('date').p for i in I}
F={i:P[i].abs_fc.where(by[i].reindex(P[i].index).notna()) for i in I}
Ys=range(2024,2027); T=(2024,2026); W='2024-04-01'
b0v={Y:E.summarize(E.run_policy(P,by,{},False,(2005,Y-1),fixed_mult={y:1. for y in range(2005,Y)})[0]) for Y in Ys}
def pol(S):
    ch={}
    for Y in Ys: b=E.select(P,S,Y,True,b0v[Y],[],'x'); ch[Y]=b and b[0]
    print({y:(c and tuple(round(c[k],3) for k in('qR','qP','m','thL','thR','thP'))) for y,c in ch.items()}); return ch,E.run_policy(P,S,ch,True,T)[0]
def resim(paths,PP=P,mult=1.):
    out={}
    for i in I:
        o=PP[i]; n=o.index[o.index.year>=2024]; a=paths[i].reindex(n).fillna(1.); t=o.n0.copy(); t.loc[n]*=a
        s=core.simulate_positions(o[["dP","roll_today","valued","unscorable"]],t,i,mult if i=='COCOA' else 1.).loc[n].copy(); s['a']=a; s['unscorable']=o.unscorable; s['net']=(s.gross-s.cost)/core.K; out[i]=s
    return out
one={i:pd.Series(1.,P[i].index) for i in I}
cB3,B3=pol(by); cR,rule=pol(F)
C=json.load(open(R+'/posthoc/outputs/caps.json'))['cap_b3']; cap0=float(C.get('2024') or C.get(2024)); print('cap',cap0)
A=dict(B0=one,B3={i:B3[i].a for i in I},rule={i:rule[i].a for i in I},cap={i:(cap0/P[i].abs_fc).clip(upper=1).fillna(1) for i in I})
d={k:resim(v) for k,v in A.items()}
row=[]
for nm,a,b in (('ext',W,'2026-12-31'),('2024Q2-Q4',W,'2024-12-31'),('2025','2025','2025'),('2026','2026','2026')):
    for k,r in d.items():
        x=E.portfolio(r).loc[a:b]; g=dict(period=nm,policy=k,n=len(x),ret=x.mean()*25600,vol=x.std()*1600,es95=100*V.es95(x),es_sd=V.es95(x)/x.std(),cost=sum(r[i].cost.loc[a:b].sum() for i in I)/6/core.K/len(x)*25600)
        for i in I: q=r[i].net.loc[a:b].dropna(); g['es_'+i]=100*V.es95(q); g['ret_'+i]=q.mean()*25600
        g['zero_days_cocoa']=int((r['COCOA'].a.loc[a:b]==0).sum()); g['mean_a']=np.mean([r[i].a.loc[a:b].mean() for i in I]); row.append(g)
M=pd.DataFrame(row); M.to_csv('/tmp/w/ext_metrics.csv',index=False); print(M.round(3).to_string())
for i in I:
    q=P[i].loc[W:]; print(i,'days',len(q),'no quote',int((q.valued==0).sum()),'unscorable',int(q.unscorable.sum()),'rolls',int(q.roll_today.sum()),'med|F| %.1f'%q.abs_fc.median(),'>3s',int((q.dP.abs()/q.sigma_price.shift(1)>3).sum()),'max |ret| %.1f%%'%(100*(q.dP/q.price.shift()).abs().max()))
def boot(d,lab,B=2000,L=20):
    D=pd.DataFrame({k:E.portfolio(r).loc[W:] for k,r in d.items()}); n=len(D); X=D.values; c=list(D); g=np.random.default_rng(5)
    es=lambda x:V.es95(pd.Series(x))
    f=lambda X:np.array([[es(X[:,j])*100,X[:,j].mean()*25600,es(X[:,j])/X[:,j].std(ddof=1)] for j in range(X.shape[1])])
    o=f(X); st=g.integers(0,n-L+1,(B,int(np.ceil(n/L)))); b=np.array([f(X[(s[:,None]+np.arange(L)).ravel()[:n]]) for s in st]); print('\n',lab,'n',n,'blocks',L)
    for x,y in (('rule','B3'),('cap','B3'),('B3','B0'),('rule','B0'),('cap','B0'),('rule','cap')):
        i,j=c.index(x),c.index(y); print(x,'-',y,*['%s %.3f [%.3f, %.3f]'%(m,o[i,k]-o[j,k],*np.quantile(b[:,i,k]-b[:,j,k],[.025,.975])) for k,m in enumerate(('ES95','ret','ES/sd'))])
    return D
D=boot(d,'main'); D.to_csv('/tmp/w/ext_daily.csv')
# 可可流動性壓力：>3σ 當日與其後兩日不成交
o=P['COCOA']; j=(o.dP.abs()/o.sigma_price.shift(1)>3)&(o.index>=W); fr=(j|j.shift(1,fill_value=False)|j.shift(2,fill_value=False))
print('cocoa frozen days',int(fr.sum())); PP=dict(P); q=o.copy(); q.loc[fr&(o.roll_today!=1),'valued']=0; PP['COCOA']=q
boot({k:resim(v,PP) for k,v in A.items()},'cocoa no trading after 3-sigma')
boot({k:resim(v,P,4.) for k,v in A.items()},'cocoa cost x4')
