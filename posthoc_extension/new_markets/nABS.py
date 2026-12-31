"""標籤是否造成減倉落點：15 特徵改用絕對損失標籤。python nABS.py new|old"""
import sys,re; s=open('/tmp/w/nCUT.py').read(); i=s.index('J=[]'); exec(s[:i])
L=open('/home/user/seanideslab/agrifutures-riskalert-dss/posthoc/lib.py').read(); j=L.index('def relabel'); INST=I; exec(L[j:L.index('\ndef ',L.index('def absolute_label')+5)])
Q=absolute_label(); pa=E.fit_predict(Q,core.FEATS,'logit','x'); ba={i:pa[pa.instrument==i].set_index('date').p for i in I}
def one(Y): b=E.select(P,ba,Y,True,b0y(Y),[],'x'); return Y,b and b[0]
with X(4) as e: c=dict(e.map(one,Ys))
q=E.run_policy(P,ba,c,True,(2008,2024))[0]; A['Abs']={i:q[i].a for i in I}
D['F']=E.portfolio(resim(A['F'],(2008,2024))).loc[:END]; D['Abs']=E.portfolio(resim(A['Abs'],(2008,2024))).loc[:END]; print(m,'infeasible',[y for y in c if c[y] is None])
for k in('B0','B3','Abs','F'): x=D[k]; print(k,'ES %.3f vol %.2f r %.2f ret %.2f'%(100*V.es95(x),x.std()*1600,V.es95(x)/x.std(),x.mean()*25600))
o=[]
for i in I: z=pd.DataFrame({'f':F[i],**{k:A[k][i] for k in('B3','Abs','F')}}).loc['2008':END].dropna(); z['q']=pd.qcut(z.f.rank(method='first'),5,labels=False)+1; o.append(z)
o=pd.concat(o)
for k in('B3','Abs','F'): u=1-o[k]; print(k,'cut share by q',(u.groupby(o.q).sum()/u.sum()).round(3).tolist(),'mean a %.3f risk-w %.3f'%(o[k].mean(),(o[k]*o.f).sum()/o.f.sum()))
boot(D[['B3','Abs','F']],(('Abs','B3'),('F','Abs')))
bad=[y for y in c if c[y] is None]
if bad: print('without',bad); G=D[~D.index.year.isin(bad)]; [print(k,'ES %.3f vol %.2f r %.2f'%(100*V.es95(G[k]),G[k].std()*1600,V.es95(G[k])/G[k].std())) for k in('B0','B3','Abs','F')]; boot(G[['B3','Abs','F']],(('Abs','B3'),('F','Abs'))); h=o[~o.index.year.isin(bad)]; print('a',{k:(round(h[k].mean(),3),round((h[k]*h.f).sum()/h.f.sum(),3)) for k in('B3','Abs','F')},{k:((1-h[k]).groupby(h.q).sum()/(1-h[k]).sum()).round(3).tolist() for k in('B3','Abs','F')})
ds=np.sort(o.index.unique()); ix=o.index.map({t:n for n,t in enumerate(ds)}).values; n=len(ds); lo_=o.q.values<=2
Sh=lambda w:np.array([((1-o[k].values)*w)[lo_].sum()/((1-o[k].values)*w).sum() for k in('B3','Abs','F')]); g=np.random.default_rng(5); B=[]
for _ in range(1000): s=g.integers(0,n-19,int(np.ceil(n/20))); B.append(Sh(np.bincount((s[:,None]+np.arange(20)).ravel()[:n],minlength=n)[ix].astype(float)))
B=np.array(B); e=Sh(np.ones(len(o))); print('low-size share',e.round(3),'Abs-B3 %.3f [%.3f, %.3f]'%(e[1]-e[0],*np.quantile(B[:,1]-B[:,0],[.025,.975])),'F-B3 %.3f [%.3f, %.3f]'%(e[2]-e[0],*np.quantile(B[:,2]-B[:,0],[.025,.975])))
