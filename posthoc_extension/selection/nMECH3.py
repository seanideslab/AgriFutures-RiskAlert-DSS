import pickle,sys,numpy as np,pandas as pd,re
m=sys.argv[1]; import os; os.environ['NR']={'new':'/tmp/w/newrepo','old':'/tmp/w/realrepo'}[m]
exec(open('/tmp/w/ntest.py').read().split("if __name__=='__main__':")[0]); P,A0,ch,caps,D,by,bf=pickle.load(open(f'/tmp/w/{m}_main.pkl','rb'))
J=pd.read_pickle(f'cut_{m}.pkl'); cy=eval(re.search(r'capV (\{.*?\})',open(f'capf_{m}_0.5.log').read())[1])
s0=resim(A0['B0'],(2008,2024)); dates=pd.DatetimeIndex(sorted(J.date.unique())); H={k:[] for k in('B3','F','cap5')};Z=[];b=[];Fa=[]
for i in I:
    o=P[i]; ps=core.cfg.loc[i,'Pointsize']; s=o.sigma_price.shift(1); Z.append((o.dP/s).reindex(dates).fillna(0).values); b.append((s0[i].held.shift(1).fillna(0)*ps*s/core.K).reindex(dates).fillna(0).values/len(I))
    j=J[J.i==i].set_index('date'); f=o.abs_fc; capa=(pd.Series(f.index.year,index=f.index).map(cy)/f).clip(upper=1).fillna(1)
    for k in('B3','F'): H[k].append(j[k].reindex(o.index).shift(2).reindex(dates).fillna(1).values)
    H['cap5'].append(capa.shift(2).reindex(dates).fillna(1).values); Fa.append(f.shift(2).reindex(dates).fillna(0).values)
Q=pickle.load(open(f'sel_{m}_F.pkl','rb'))
def pk(Y):
    L=Q[Y][0]; ok=[j for j,x in enumerate(L) if x[1]['a_mean']>=.5]; return L[min(ok,key=lambda j:L[j][1]['es95'])][0] if ok else None
qn=E.run_policy(P,bf,{Y:pk(Y) for Y in range(2008,2025)},True,(2008,2024))[0]; H['FN']=[qn[i].a.reindex(P[i].index).shift(2).reindex(dates).fillna(1).values for i in I]
Z=np.column_stack(Z);b=np.column_stack(b);H={k:np.column_stack(v) for k,v in H.items()};Fa=np.column_stack(Fa); y=dates.year.values
mk=lambda a:b*a; W=dict(B0=b,const=np.where(Fa>0,b/np.maximum(Fa,1e-9),0)*10,**{k:mk(H[k]) for k in H}); 
for k in('B3','F','FN'): W[k+' pause->.5']=mk(np.where(H[k]==0,.5,H[k]))
S=np.corrcoef(Z.T)*np.outer(Z.std(0),Z.std(0)); es=lambda x:np.sort(-x)[::-1][:int(np.ceil(.05*len(x)))].mean()/x.std(ddof=1); g=np.random.default_rng(20261231); pm=[g.permutation(len(Z)) for _ in range(1000)]
R={}; ku=lambda x:((x-x.mean())**4).mean()/x.var()**2
F2=Fa[y>=2008]; print(m,'kurt multiplier of |F| by market',[round(float((F2[:,j]**4).mean()/(F2[:,j]**2).mean()**2),2) for j in range(F2.shape[1])],'capped',[round(float(((F2*H['cap5'])[:,j]**4).mean()/((F2*H['cap5'])[:,j]**2).mean()**2),2) for j in range(F2.shape[1])])
ku=lambda x:((x-x.mean())**4).mean()/x.var()**2
for k,w in W.items():
    v=np.sqrt(np.einsum('ti,ij,tj->t',w,S,w)); q=v**2; R[k]=np.array([es((w*Z[p]).sum(1)) for p in pm]); a=(w*Z).sum(1)
    std=a/np.maximum(v,1e-12); std=std[v>1e-9]
    ins=np.mean([3*np.mean(w[:,j]**4)/np.mean(w[:,j]**2)**2 for j in range(w.shape[1])])
    print(m,'%-14s ratio %.3f perm %.3f | kurt actual %.2f mixture(normal) %.2f inst-mixture %.2f | CV %.2f pause %.2f port0 %.3f | ratio of conditionally standardized %.3f kurt %.2f'%(k,es(a),R[k].mean(),ku(a),3*(q**2).mean()/q.mean()**2,ins,v.std()/v.mean(),(H.get(k.split()[0],np.ones(1))==0).mean(),(v<1e-9).mean(),es(std),ku(std)))
    gy={Y:round(float(np.sqrt(q[y==Y].mean())/np.sqrt(q.mean())),2) for Y in(2008,2009,2010,2011,2014,2020)}; print('    rms by yr',gy)
for a,c in(('cap5','F'),('cap5','FN'),('FN','B3'),('FN pause->.5','FN'),('FN','F')):
    d=R[a]-R[c]; print('  perm',a,'-',c,'%+.3f [%.3f, %.3f]'%(d.mean(),*np.quantile(d,[.025,.975])))
x=pd.Series((W['F']*Z).sum(1),dates); t=x.nsmallest(int(np.ceil(.05*len(x)))); print('mean a 2009',{k:round(float(H[k][y==2009].mean()),2) for k in H},'share days 2009',(y==2009).mean())
