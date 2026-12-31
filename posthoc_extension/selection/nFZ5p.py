"""聯合 VaR–ES 模型改用五日目標，每次一個模型：python nFZ5p.py mcl|net|one FZ_15|FZ_14|FZ_F|FZ_15_log；全部完成後 python nFZ5p.py <target> sum
mcl=五日最大累積損失（與警示標籤同視窗），net=五日淨報酬，one=原本的一日淨報酬（檢查用）。"""
import sys,os,pickle; tgt,mod=sys.argv[1:3]; R='/tmp/w/realrepo'; sys.path[:0]=[R+'/posthoc',R+'/src']; O=f'/tmp/w/fz5_{tgt}'; os.makedirs(O,exist_ok=True); os.environ['CHECKS_OUT']=O
s=open('/home/user/seanideslab/agrifutures-riskalert-dss/posthoc/checks2.py').read(); s=s[:s.index("PARTS = dict")]
a="y1=P[i].r0.shift(-2) * 100, av=pd.Series(P[i].index, P[i].index).shift(-2),"; assert s.count(a)==1
if tgt!='one': s=s.replace(a,"y1=%s, av=pd.to_datetime(P[i].label_available_date),"%{'mcl':'-P[i].L0*100','net':'P[i].r0.rolling(5,min_periods=5).sum().shift(-6)*100'}[tgt])
exec(s)
FS=dict(FZ_15=(core.FEATS,["ls"]),FZ_14=(OTHER,["ls"]),FZ_F=(["abs_fc"],["lf"]),FZ_15_log=(core.FEATS,["ls","lf"]))
if mod!='sum':
    f=f'{O}/{mod}.pkl'; d,t=_fz_scores(*FS[mod]); pickle.dump((d,t),open(f,'wb')); r=fit_policy(by_inst(d))[0]; pickle.dump((d,t,r),open(f,'wb')); print(tgt,mod,'ok')
else:
    rule=show('rule',fit_policy(F)[0]); base=E.portfolio(b3); L={}; port={}
    for n in FS:
        d,t,r=pickle.load(open(f'{O}/{n}.pkl','rb')); sc=by_inst(d); L[n]=t.set_index(['date','instrument']).loss; port[n]=show(n,r)
        print(n,'n',len(t),'loss %.4f hit %.4f rho %.3f'%(t.loss.mean(),t.hit.mean(),np.mean([sc[i].corr(P[i].abs_fc,method='spearman') for i in INST])))
        diff(f'{n} - B3',port[n],base); diff(f'{n} - rule',port[n],rule)
    for n in('FZ_15_log','FZ_15','FZ_14'): diff(f'{n} - FZ_F',port[n],port['FZ_F'])
    daily,rng=pd.DataFrame(L).dropna(),np.random.default_rng(5)
    for a_,b_ in(('FZ_15','FZ_F'),('FZ_14','FZ_F'),('FZ_15_log','FZ_F')):
        g=(daily[a_]-daily[b_]).groupby('date').agg(['sum','count']).values; bs=[]
        for _ in range(2000): z=g[blocks(rng,len(g))]; bs.append(z[:,0].sum()/z[:,1].sum())
        DIFF.append(dict(contrast=f'{a_} - {b_}',quantity='fz0_loss',estimate=g[:,0].sum()/g[:,1].sum(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975)))
    print(pd.DataFrame(ROWS).round(5).to_string()); [print(d['contrast'],d['quantity'],'%.3f [%.3f, %.3f]'%(d['estimate'],d['lo'],d['hi'])) for d in DIFF if 'ret' not in d['quantity']]
    pd.DataFrame(DAILY).to_csv(f'{O}/fz_daily.csv'); pd.DataFrame(DIFF).to_csv(f'{O}/fz_contrasts.csv',index=False)
