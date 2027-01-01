"""暫停（a=0）對 ES95/s.d. 的作用：保留部位、置換標準化報酬；反事實把暫停改成減半或改成連續縮減。"""
import sys; sys.path[:0]=['/tmp/w/realrepo/posthoc','/tmp/w/realrepo/src']; import json,numpy as np,pandas as pd,lib
from lib import *
caps=json.load(open(f"{lib.ROOT}/posthoc/outputs/caps.json")); cap=lib.cap_path({int(k):v for k,v in caps['cap_b3'].items()},TEST); rule=fit_policy(signal('abs_fc'))[0]; one=fit_policy(by_inst(E.fit_predict(P,['abs_fc'],'logit','x')))[0]
dates=B0.index; Z=[];B=[];A={k:[] for k in('B0','cap','rule','F','B3')}; W={k:[] for k in A}; R=dict(B0=b0,cap=cap,rule=rule,F=one,B3=b3)
for i in INST:
    o=P[i]; ps=core.cfg.loc[i,'Pointsize']; s=o.sigma_price.shift(1); Z.append((o.dP/s).reindex(dates).fillna(0).values)
    for k,r in R.items():
        W[k].append((r[i].held.shift(1).fillna(0)*ps*s/core.K).reindex(dates).fillna(0).values/6); A[k].append(r[i].a.shift(2).reindex(dates).fillna(1).values)
Z=np.column_stack(Z); W={k:np.column_stack(v) for k,v in W.items()}; A={k:np.column_stack(v) for k,v in A.items()}; b=W['B0']
C={k:W[k] for k in W}
for k in('B3','rule','F'):
    C[k+'~']=b*A[k]                                   # 近似檢查
    C[k+' pause->0.5']=b*np.where(A[k]==0,.5,A[k])
    C[k+' full/pause only']=b*np.where(A[k]==.5,1,A[k])
    lam=np.array([A[k][:,j].mean() for j in range(6)]); C[k+' constant mean']=b*lam
C={k:v for k,v in C.items() if k in("B0","cap","rule","F","B3","B3 pause->0.5","rule pause->0.5","F pause->0.5","B3~","rule~")}
g=np.random.default_rng(20261231); perm=[g.permutation(len(Z)) for _ in range(2000)]; S=np.corrcoef(Z.T)*np.outer(Z.std(0),Z.std(0)); es=lambda x:V.es95(x)/x.std(ddof=1)
D={k:np.array([es((w*Z[p]).sum(1)) for p in perm]) for k,w in C.items()}
for k,w in C.items():
    v=np.sqrt(np.einsum('ti,ij,tj->t',w,S,w)); q=v**2; kp=3*(q**2).mean()/q.mean()**2
    print('%-22s act %.3f perm-B0 %+.3f [%.3f,%.3f] | cond vol CV %.2f mixture kurt %.2f zero share port %.3f inst %.3f top5%%/rms %.2f'%(k,es((w*Z).sum(1)),(D[k]-D['B0']).mean(),*np.quantile(D[k]-D['B0'],[.025,.975]),v.std()/v.mean(),kp,(np.abs(w).sum(1)==0).mean(),(w==0).mean(),np.quantile(v,.95)/np.sqrt(q.mean())))
x={k:(A[k]==0).mean() for k in A}; print('pause share',x,{k:(A[k]==.5).mean() for k in A}); F_=np.column_stack([P[i].abs_fc.shift(2).reindex(dates).values for i in INST]); print({k:[round(float((A[k][(F_>=a)&(F_<c)]==0).mean()),3) for a,c in((0,5),(5,10),(10,15),(15,21))] for k in('B3','rule','F')})
for a,c in(('B3 pause->0.5','B3'),('rule pause->0.5','rule'),('F pause->0.5','F')): d=D[a]-D[c]; print(a,'-',c,'%.3f [%.3f,%.3f]'%(d.mean(),*np.quantile(d,[.025,.975])))
