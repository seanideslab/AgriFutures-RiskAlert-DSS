"""等波動檢查：四個樣本與 14 市場，單變數模型／單純上限／部位規則 對 AI 警示（ES95、ES95/s.d.、縮到警示波動的 ES95）。"""
import pandas as pd,numpy as np,sys; exec(open('/tmp/w/ntest.py').read().split("if __name__=='__main__':")[0])
rd=lambda f:pd.read_csv('/tmp/w/'+f,index_col=0,parse_dates=True)
o=rd('old_main.pkl.csv').join(rd('F_old.csv')).loc[:'2024-03-28']; n=rd('new_main.pkl.csv').join(rd('F_new.csv')).loc[:'2024-03-28']
ox=rd('ext_daily.csv').join(rd('F_ext.csv')); nx=rd('new_ext.pkl.csv').join(rd('F_newx.csv')).loc['2024-04-01':]
mix=lambda a,b:(a*8).add(b*6,fill_value=0)/14
for k,D in dict(old=o,oldx=ox,new=n,newx=nx,all14=mix(n,o),all14x=mix(nx,ox)).items():
    D=D[['B0','B3','F','cap','rule']]; assert D.notna().all().all(),D.isna().sum(); s=D.std(); e={c:100*V.es95(D[c]) for c in D}
    print('\n##',k,len(D),{c:'ES %.3f vol %.2f r %.2f eqES %.3f'%(e[c],s[c]*1600,e[c]/100/s[c],e[c]*s.B3/s[c]) for c in D}); boot(D,(('F','B3'),('cap','B3'),('rule','B3'),('F','cap'),('B3','B0'),('F','B0')))
