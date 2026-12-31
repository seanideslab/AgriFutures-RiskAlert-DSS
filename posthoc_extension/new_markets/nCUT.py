"""減倉落在哪些倉位日：python nCUT.py new|old。五分位以各商品全期 |F| 分組；risk=|F|（部位風險代理）。"""
import sys,os,pickle; m=sys.argv[1]; os.environ['NR']={'new':'/tmp/w/newrepo','old':'/tmp/w/realrepo'}[m]
exec(open('/tmp/w/ntest.py').read().split("if __name__=='__main__':")[0]); P,A,ch,caps,D,by,bf=pickle.load(open(f'/tmp/w/{m}_main.pkl','rb')); c={}
for Y in Ys: b=E.select(P,bf,Y,True,b0y(Y),[],'x'); c[Y]=b and b[0]
q=E.run_policy(P,bf,c,True,(2008,2024))[0]; A['F']={i:q[i].a for i in I}
d0=resim(A['B0'],(2008,2024)); J=[]
for i in I:
    f=F[i].loc['2008':END]; z=pd.DataFrame({'f':f,'net0':d0[i].net,**{k:A[k][i] for k in('B3','F','cap','rule')}}).loc['2008':END].dropna(); z['q']=pd.qcut(z.f.rank(method='first'),5,labels=False)+1; z['i']=i; z['date']=z.index; J.append(z)
J=pd.concat(J,ignore_index=True); J.to_pickle(f'/tmp/w/cut_{m}.pkl'); K=('B3','F','cap','rule')
print(m,len(J),'mean a',{k:round(J[k].mean(),3) for k in K},'risk-weighted a',{k:round((J[k]*J.f).sum()/J.f.sum(),3) for k in K},'f^2-weighted',{k:round((J[k]*J.f**2).sum()/(J.f**2).sum(),3) for k in K})
g=J.groupby('q'); print(pd.DataFrame({'f':g.f.mean(),'sd0':g.net0.std()*1e4,**{'a_'+k:g[k].mean() for k in K},**{'cutshare_'+k:(1-J[k]).groupby(J.q).sum()/(1-J[k]).sum() for k in K}}).round(3).to_string())
# 區塊拔靴：減倉額度落在最小兩組、最大一組的占比差，及曝險風險加權差
ds=np.sort(J.date.unique()); ix=J.date.map({t:n for n,t in enumerate(ds)}).values; n=len(ds)
def S(w):
    o=[]
    for k in('B3','F'):
        u=(1-J[k].values)*w; o+=[u[J.q.values<=2].sum()/u.sum(),u[J.q.values==5].sum()/u.sum(),(J[k].values*w).sum()/w.sum(),(J[k].values*J.f.values*w).sum()/(J.f.values*w).sum()]
    o=np.array(o); return o[4:]-o[:4]
g=np.random.default_rng(5); B=[]
for _ in range(1000):
    s=g.integers(0,n-19,int(np.ceil(n/20))); w=np.bincount((s[:,None]+np.arange(20)).ravel()[:n],minlength=n)[ix].astype(float); B.append(S(w))
for l,e,lo,hi in zip(('share Q1-2','share Q5','mean a','risk-w a'),S(np.ones(len(J))),*np.quantile(B,[.025,.975],axis=0)): print('F-B3',l,'%.3f [%.3f, %.3f]'%(e,lo,hi))
