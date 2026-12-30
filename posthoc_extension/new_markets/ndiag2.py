"""事後檢查（看過主要結果後）：python ndiag.py"""
import pickle,sys; exec(open('/tmp/w/ntest.py').read().split("if __name__=='__main__':")[0])
P,A,ch,caps,D,by,bf=pickle.load(open('/tmp/w/new_main.pkl','rb')); bad=[2009,2010,2011,2015]
if sys.argv[1]=='a':
    print('excl infeasible years'); boot(D[~D.index.year.isin(bad)],PAIRS)
    for y0,y1 in((2008,2015),(2016,2024)): print(y0,y1); boot(D.loc[str(y0):str(y1)],PAIRS[:2])
elif sys.argv[1]=='b':
    # groups & |F|
    for nm,g in(('livestock',['LIVECOW','FEEDCOW','LEANHOG']),('crops',['SOYMEAL','SOYOIL','REDWHEAT','COTTON2','OJ'])):
        d={k:resim({i:A[k][i] for i in I},(2008,2024)) for k in A} if nm=='livestock' else d
        q=pd.DataFrame({k:sum(d[k][i].net.reindex(D.index).fillna(0) for i in g)/len(g) for k in d}).loc[:END]; q=q.reindex(D.index); print(nm,{k:round(100*V.es95(q[k]),3) for k in q}); boot(q,PAIRS[:2],B=1000)
    for i in I:
        o=P[i].loc['2008':END]; print(i,'med|F| %.1f'%o.abs_fc.median(),'share|F|>12: %.2f'%(o.abs_fc>12).mean(),'corr |F|,abs loss proxy %.2f'%o.abs_fc.shift(2).corr(o.r0.abs(),method='spearman'),'corr p,|F| %.2f'%by[i].corr(o.abs_fc,method='spearman'))
    x=pd.concat([pd.DataFrame(dict(a=A['B3'][i],f=P[i].abs_fc)).loc['2008':END].dropna() for i in I]); print(x.groupby('a').f.agg(['mean','size']))
elif sys.argv[1]=='c':
    # |F| 同大小日內洗牌 B3（年×商品×五分位），與日期輪轉
    T=(2008,2024); g=np.random.default_rng(int(sys.argv[3])); act=100*V.es95(D.B3); b0=100*V.es95(D.B0); R1=[];R2=[]
    idx={i:P[i].loc['2008':'2024'].index for i in I}; grp={i:(P[i].abs_fc.loc[idx[i]].groupby(idx[i].year).transform(lambda s:pd.qcut(s.rank(method='first'),5,labels=False))+10*idx[i].year).values for i in I}
    def gross(paths): r=resim(paths,T); return 100*V.es95(E.portfolio({i:x.assign(net=x.gross/core.K) for i,x in r.items()}).loc[:END])
    base={i:A['B3'][i].reindex(idx[i]).fillna(1).values for i in I}; actg=gross({i:pd.Series(base[i],idx[i]) for i in I}); b0g=gross(A['B0'])
    for k in range(int(sys.argv[2])):
        q={}
        for i in I:
            v=base[i].copy(); 
            for u in np.unique(grp[i]): m=np.where(grp[i]==u)[0]; v[m]=v[g.permutation(m)]
            q[i]=pd.Series(v,idx[i])
        R1.append(gross(q)); u=g.uniform(.05,.95); R2.append(gross({i:pd.Series(np.roll(base[i],int(u*len(base[i]))),idx[i]) for i in I}))
    print('gross: B0 %.3f B3 %.3f | within-size %.3f [%.3f, %.3f] | rotate %.3f [%.3f, %.3f] min %.3f'%(b0g,actg,np.mean(R1),*np.quantile(R1,[.025,.975]),np.mean(R2),*np.quantile(R2,[.025,.975]),min(R2)),'share residual timing',(np.mean(R1)-actg)/(b0g-actg),'rotation share',(np.mean(R2)-actg)/(b0g-actg))
elif sys.argv[1]=='d':
    b0v={Y:b0y(Y) for Y in Ys}; c={}
    for Y in Ys: b=E.select(P,bf,Y,True,b0v[Y],[],'x'); c[Y]=b and b[0]
    q=E.run_policy(P,bf,c,True,(2008,2024))[0]; D['F']=E.portfolio(q).loc[:END]; print('|F| logit infeasible',[y for y in c if c[y] is None],'ES %.3f'%(100*V.es95(D.F))); boot(D,(('F','B3'),),B=1000)
