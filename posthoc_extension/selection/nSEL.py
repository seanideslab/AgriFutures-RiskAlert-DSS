"""門檻選擇規則比較：python nSEL.py <old|oldx|new|newx> <B3|rule|F>：存每年八組候選的驗證期日報酬與參數。"""
import sys,os,pickle,warnings; warnings.filterwarnings('ignore'); m,k=sys.argv[1:3]
src=open('/tmp/w/ntest.py').read().split("if __name__=='__main__':")[0]
if m=='oldx':
    s=open('/tmp/w/ext_test.py').read(); exec(s[:s.index('b0v=')]); pF=E.fit_predict(P,['abs_fc'],'logit','x'); bf={i:pF[pF.instrument==i].set_index('date').p for i in I}
else:
    os.environ.update({'old':{'NR':'/tmp/w/realrepo'},'new':{'NR':'/tmp/w/newrepo'},'newx':{'NR':'/tmp/w/newrepo2','LAST':'2026','END':'2026-12-28'}}[m])
    exec(src); P,A,ch,caps,D,by,bf=pickle.load(open(f'/tmp/w/{dict(new="new_main",old="old_main",newx="new_ext")[m]}.pkl','rb')); F={i:P[i].abs_fc.where(by[i].reindex(P[i].index).notna()) for i in I}
Y0=range(2024,2027) if m.endswith('x') else range(2008,2025); S=dict(B3=by,rule=F,F=bf)[k]; O={}
for Y in Y0:
    vy=(2005,Y-1); sc=np.concatenate([S[i][(S[i].index.year>=2005)&(S[i].index.year<Y)].values for i in I]); L=[]
    for c in E.candidates(sc,True):
        r=E.run_policy(P,S,{y:c for y in range(2005,Y)},True,vy)[0]; z=E.summarize(r); L.append((c,z,E.portfolio(r)))
    b=E.run_policy(P,by,{},False,vy,fixed_mult={y:1. for y in range(2005,Y)})[0]; O[Y]=(L,E.summarize(b),E.portfolio(b))
pickle.dump(O,open(f'/tmp/w/sel_{m}_{k}.pkl','wb')); print(m,k,'ok')
