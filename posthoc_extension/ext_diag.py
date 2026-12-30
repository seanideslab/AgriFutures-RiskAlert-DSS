import re
s=open('/tmp/w/ext_test.py').read(); s=s[:s.index('row=[]')]; exec(s)
tr=[]; E.select(P,by,2025,True,b0v[2025],tr,'x'); t=pd.DataFrame(tr); t['drop_pp']=100*(b0v[2025]['ann']-t.ann); print(t[['qR','qP','m','drop_pp','es95','a_mean','feasible']].round(4).to_string()); print('B0 val',b0v)
c2={**cB3,2025:cB3[2024]}; x=E.run_policy(P,by,c2,True,T)[0]; A['B3c']={i:x[i].a for i in I}; d['B3c']=resim(A['B3c'])
D=pd.DataFrame({k:E.portfolio(r).loc[W:] for k,r in d.items()}); 
def ci(D,a,b,B=2000,L=20):
    n=len(D); X=D[[a,b]].values; g=np.random.default_rng(5); es=lambda v:V.es95(pd.Series(v))*100; h=lambda X:es(X[:,0])-es(X[:,1])
    st=g.integers(0,n-L+1,(B,int(np.ceil(n/L)))); v=[h(X[(q[:,None]+np.arange(L)).ravel()[:n]]) for q in st]; return '%.3f [%.3f, %.3f]'%(h(X),*np.quantile(v,[.025,.975]))
print({k:round(100*V.es95(D[k]),3) for k in D}, 'B3c 2025',100*V.es95(D.B3c['2025']))
print('carry-over: rule-B3c',ci(D,'rule','B3c'),'cap-B3c',ci(D,'cap','B3c'))
Z=D[D.index.year!=2025]; print('excl 2025 rule-B3',ci(Z,'rule','B3'),'cap-B3',ci(Z,'cap','B3'))
for y in(2024,2025,2026): Z=D[D.index.year==y]; print(y,'rule-B3',ci(Z,'rule','B3'),'cap-B3',ci(Z,'cap','B3'))
# equal-vol B0
print('B0 scaled to B3 vol ES',100*V.es95(D.B0)*D.B3.std()/D.B0.std())
for z in('CORN','WHEAT'): print(z, P[z].loc[W:].groupby(lambda t:t.year)[['fc_comb','abs_fc']].median().round(1).T.to_string())
pr['yr']=pr.date.dt.year; PB={i:pr[pr.instrument==i].set_index('date').p for i in I}; J=pd.concat([pd.DataFrame({'y':P[i].y,'p':PB[i].reindex(P[i].index)}).loc[W:].dropna() for i in I]); base=pd.concat([P[i].y.loc['2000':'2023'] for i in I]).mean(); print('Brier',((J.p-J.y)**2).mean(),'const hist',((base-J.y)**2).mean(),'rate',J.y.mean(),base,len(J))
pd.DataFrame({k:A[k]['COCOA'] for k in('B0','B3','rule','cap')}).loc[W:].to_csv('/tmp/w/ext_cocoa_mult.csv'); pd.DataFrame({k:A[k]['COFFEE'] for k in('B0','B3','rule','cap')}).loc[W:].to_csv('/tmp/w/ext_coffee_mult.csv')
sw={k:sum((A[k][i].loc[W:].diff().abs()>0).sum() for i in I)/6/(690/256) for k in('B3','rule')}; print('switch',sw)
for y in(2024,2025,2026): print(y,'mean mult',{k:round(np.mean([A[k][i].loc[W:][A[k][i].loc[W:].index.year==y].mean() for i in I]),2) for k in('B3','B3c','rule','cap')})
