s=open('spr2.py').read(); exec(s[:s.index('m=lambda v')])
import pickle
def cs(k): return None
_s=open("ntest.py").read(); exec(_s[_s.index("def resim"):_s.index("def capres")])
cl=open('/tmp/w/capf_oldx_0.5.log').read().split('\n')[0]; cv=pd.Series(eval(cl[cl.index('{'):])); yr=(2024,2026)
d['capV']=resim({i:(P[i].index.year.to_series(index=P[i].index).map(cv)/P[i].abs_fc).clip(upper=1).fillna(1) for i in I},yr)
pF=E.fit_predict(P,['abs_fc'],'logit','x'); bf={i:pF[pF.instrument==i].set_index('date').p for i in I}; Q=pickle.load(open('sel_oldx_F.pkl','rb')); c={}
for Y in range(2024,2027):
    L,b,_=Q[Y]; j=[n for n,(_,z,_) in enumerate(L) if z['a_mean']>=.5 and b['ann']-z['ann']<=.01]; c[Y]=L[min(j,key=lambda n:L[n][1]['es95'])][0]
q=E.run_policy(P,bf,c,True,yr)[0]; d['F']=resim({i:q[i].a for i in I},yr); d2={k:real(v) for k,v in d.items()}
for lab,q in(('assumed',d),('measured',d2)):
    D=pd.DataFrame({k:E.portfolio(r).loc[W:] for k,r in q.items()}); print(lab,{k:'ES %.3f ret %.2f cost %.3f'%(100*V.es95(D[k]),D[k].mean()*25600,sum(q[k][i].cost.loc[W:].sum() for i in I)/6/core.K/len(D)*25600) for k in D}); boot(D,(('F','B3'),('capV','B3')))
for k in('F','capV'):
    ct=sum((d[k][i].loc[W:].trade_qty*(H[i].reindex(d[k][i].loc[W:].index)*core.cfg.loc[i,'Pointsize']+core.cfg.loc[i,'PerBlock']).fillna(core.cost_per_contract(i))).sum() for i in I)/6/core.K/690*25600; cr=sum((d[k][i].loc[W:].roll_qty*(H[i].reindex(d[k][i].loc[W:].index)*core.cfg.loc[i,'Pointsize']+core.cfg.loc[i,'PerBlock']).fillna(core.cost_per_contract(i))).sum() for i in I)/6/core.K/690*25600
    print('XX',k,'%.3f %.3f a %.3f'%(ct,cr,np.mean([d[k][i].a.loc[W:].mean() for i in I])))
for i in I: print('XX',i,'AMJ mean/assumed %.2f'%(H[i][H[i].index.month.isin([4,5,6])].mean()/float(core.sc.loc[i,'SpreadCost'])))
