s=open('/tmp/w/ext_test.py').read(); s=s[:s.index('Ys=range')]; exec(s)
W='2024-04-01'; J={'15':by}
prF=E.fit_predict(P,['abs_fc'],'logit','x'); J['F']={i:prF[prF.instrument==i].set_index('date').p for i in I}
ev={}
for Y in (2024,2025,2026):
    ev[Y]=np.concatenate([P[i].y[(P[i].label_available_date<pd.Timestamp(f'{Y}-01-01'))&(P[i].index>='2000')].dropna() for i in I]).mean()
D=pd.concat([pd.DataFrame({'y':P[i].y,'a':J['15'][i].reindex(P[i].index),'f':J['F'][i].reindex(P[i].index),'inst':i}).loc[W:].dropna() for i in I]); D['h']=[ev[t.year] for t in D.index]
b=lambda c,d=D:((d[c]-d.y)**2).mean(); print('n',len(D),'rate',D.y.mean(),'Brier 15 %.4f F %.4f hist %.4f skill %.2f%% %.2f%%'%(b('a'),b('f'),b('h'),100*(1-b('a')/b('h')),100*(1-b('f')/b('h'))))
days=D.index.unique().sort_values(); G=D.assign(u=(D.a-D.y)**2-(D.f-D.y)**2,v=(D.a-D.y)**2-(D.h-D.y)**2,k=1).groupby(level=0)[['u','v','k']].sum().values; n=len(G); g=np.random.default_rng(5); st=g.integers(0,n-19,(2000,int(np.ceil(n/20))))
B=np.array([(lambda z:z[:2]/z[2])(G[(q[:,None]+np.arange(20)).ravel()[:n]].sum(0)) for q in st]); print('15-F',G[:,0].sum()/G[:,2].sum(),np.quantile(B[:,0],[.025,.975]),'15-hist',G[:,1].sum()/G[:,2].sum(),np.quantile(B[:,1],[.025,.975]))
from sklearn.metrics import roc_auc_score as auc; print('AUC',auc(D.y,D.a),auc(D.y,D.f)); print(D.groupby('inst').apply(lambda d:pd.Series(dict(rate=d.y.mean(),sk15=1-b('a',d)/b('h',d),skF=1-b('f',d)/b('h',d)))).round(3))
