"""|F| 單一特徵 logit 的政策：python nF.py new|old|ext"""
import sys,os,pickle; m=sys.argv[1]
os.environ.update({'new':{'NR':'/tmp/w/newrepo'},'old':{'NR':'/tmp/w/realrepo'},'ext':{'NR':'/tmp/w/realrepo'},'newx':{'NR':'/tmp/w/newrepo2','LAST':'2026','END':'2026-12-28'}}[m])
if m=='ext':
    s=open('/tmp/w/ext_test.py').read(); s=s[:s.index('row=[]')]; exec(s); pf=E.fit_predict(P,['abs_fc'],'logit','x'); bf={i:pf[pf.instrument==i].set_index('date').p for i in I}
    c,q=pol(bf); d['F']=resim({i:q[i].a for i in I}); D=pd.DataFrame({k:E.portfolio(r).loc[W:] for k,r in d.items()})
    src=open('/tmp/w/ntest.py').read(); exec(src[src.index('def boot'):src.index('PAIRS=')])
else:
    exec(open('/tmp/w/ntest.py').read().split("if __name__=='__main__':")[0]); P,A,ch,caps,D,by,bf=pickle.load(open(f'/tmp/w/{dict(new="new_main",old="old_main",newx="new_ext")[m]}.pkl','rb')); c={}
    for Y in Ys: b=E.select(P,bf,Y,True,b0y(Y),[],'x'); c[Y]=b and b[0]
    q=E.run_policy(P,bf,c,True,(2008,LAST))[0]; D['F']=E.portfolio(q).loc[:END]; D.F.to_csv(f'/tmp/w/F_{m}.csv')
if m=='newx': D=D.loc['2024-04-01':]
print(m,'infeasible',[y for y in c if c[y] is None],{k:round(100*V.es95(D[k]),3) for k in D}, 'mean a F %.2f'%np.mean([q[i].a.mean() for i in I])); boot(D,(('F','B3'),('F','cap')))
