"""2024-03-29 起改用 Databento 逐契約結算價；換月與契約順序沿用 rollconfig，不補值、不合成。"""
import sys; sys.path[:0]=['/tmp/w','/tmp/w/realrepo/live']
import pandas as pd, numpy as np
from common import *
for i in INST:
    src=pd.read_csv(f"{RAW}/multiple_prices_csv/{i}.csv",parse_dates=["DATETIME"]); last=src[src.DATETIME.dt.normalize()==PAPER_END].dropna(subset=["PRICE"]).iloc[-1]
    p=pd.read_pickle(f'/tmp/w/dbn/{i}.pkl'); same=(p.diff().abs().sum(axis=1)==0)&(p.notna().sum(axis=1)>3); p=p[~same&(p.index.dayofweek<5)]
    held=int(last.PRICE_CONTRACT); rows=[]; H,Q=RC.loc[i,"HoldRollCycle"],RC.loc[i,"PricedRollCycle"]
    def g(c,t): 
        if t>expiry(i,c): return np.nan,'EXPIRED'
        v=p.at[t,c] if c in p.columns else np.nan; return v,('REAL' if v==v else 'MISSING')
    for t in p.index[p.index>PAPER_END]:
        while t>=roll_date(i,held): held=next_in(held,H)
        f,c=next_in(held,H),prev_in(held,Q); a,b,e=g(held,t),g(f,t),g(c,t)
        rows.append({"DATETIME":t+pd.Timedelta(hours=23),"CARRY":e[0],"CARRY_CONTRACT":c,"PRICE":a[0],"PRICE_CONTRACT":held,"FORWARD":b[0],"FORWARD_CONTRACT":f,"SRC_PRICE":a[1],"SRC_CARRY":e[1],"SRC_FORWARD":b[1]})
    x=pd.DataFrame(rows); cols=list(x.columns[:7]); pd.concat([src[cols],x[cols]],ignore_index=True).to_csv(f"{MP}/{i}.csv",index=False)
    fl=x.assign(date=x.DATETIME.dt.normalize())[["date","PRICE_CONTRACT","CARRY_CONTRACT","FORWARD_CONTRACT","SRC_PRICE","SRC_CARRY","SRC_FORWARD"]]; fl.to_csv(f"{MP}/{i}_source_flags.csv",index=False)
    print(i,len(x),x.DATETIME.iloc[-1].date(),dict(x.SRC_PRICE.value_counts()),dict(x.SRC_CARRY.value_counts()),'dropped dup',int(same.sum()),'rolls',list(x.PRICE_CONTRACT.unique()//100))
