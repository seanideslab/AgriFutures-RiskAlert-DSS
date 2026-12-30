"""八商品延伸：結算價面板、接點檢查、延伸 multiple_prices、面板。"""
import sys,glob,io,os; sys.path[:0]=['/tmp/w','/tmp/w/realrepo/live']; import pandas as pd,numpy as np,common as C
MON=dict(zip('FGHJKMNQUVXZ',range(1,13))); RT=dict(SOYMEAL='ZM',SOYOIL='ZL',REDWHEAT='KE',LIVECOW='LE',FEEDCOW='GF',LEANHOG='HE',COTTON2='CT',OJ='OJ')
def load(i):
    r=RT[i]
    if i not in('COTTON2','OJ'):
        d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'/tmp/w/dbn2/{r}_*.csv'))]); d['date']=pd.to_datetime(d.ts_ref.str[:10]); d=d[d.symbol.str.fullmatch(r+r'[FGHJKMNQUVXZ]\d{1,2}')]
        def code(s,t):
            m=MON[s[2]]; y=s[3:]; Y=int(y)+2000 if len(y)==2 else next(Y for Y in range(t.year,t.year+10) if Y%10==int(y)); return Y*10000+m*100
        k=d[['symbol','date']].drop_duplicates(); k['contract']=[code(s,t) for s,t in zip(k.symbol,k.date)]; d=d.merge(k,on=['symbol','date']).sort_values('ts_event')
    else:
        L=[]
        for f in sorted(glob.glob(f'/tmp/w/dbn2/{r}_2*.csv')):
            s=open(f).read()
            if s.startswith('ERR') or s.count('\n')<1: continue
            x=pd.read_csv(io.StringIO(s)); x['date']=pd.Timestamp(f[-14:-4]); L.append(x)
        d=pd.concat(L); e=d.symbol.str.extract(r'FM([A-Z])00(\d\d)!'); d['contract']=(2000+e[1].astype(int))*10000+e[0].map(MON)*100; d=d.sort_values('ts_event')
    return d[d.price>0].groupby(['date','contract']).price.last().unstack()
if __name__=='__main__':
    src='/tmp/w/newrepo/data/raw/multiple_prices_csv/'; out='/tmp/w/newrepo/data/live/'; os.makedirs(out,exist_ok=True)
    for i in RT:
        p=load(i); same=(p.diff().abs().sum(axis=1)==0)&(p.notna().sum(axis=1)>3); p=p[~same&(p.index.dayofweek<5)]
        m=pd.read_csv(src+i+'.csv',parse_dates=['DATETIME']); m['date']=m.DATETIME.dt.normalize(); w=m[(m.date>='2023-12-01')&(m.date.dt.dayofweek<5)&m.PRICE.notna()].groupby('date')[['PRICE','PRICE_CONTRACT']].last()
        db=[p.at[t,int(c)] if t in p.index and int(c) in p.columns else np.nan for t,c in zip(w.index,w.PRICE_CONTRACT)]; r=pd.Series(db,w.index)/w.PRICE-1; b=r[r.abs()>.005]
        print(i,'overlap',len(w),'missing',int(r.isna().sum()),'scale',round(float((r+1).median()),4),'>0.5%% %.1f%%'%(100*(r.dropna().abs()>.005).mean()),[(str(k.date()),round(100*v,2)) for k,v in b.items()][:8])
        end=C.PAPER_END; last=m[m.date==end].dropna(subset=['PRICE']).iloc[-1]; held=int(last.PRICE_CONTRACT); H,Q=C.RC.loc[i,'HoldRollCycle'],C.RC.loc[i,'PricedRollCycle']; co=int(C.RC.loc[i,'CarryOffset']); R=[]; miss=0
        g=lambda c,t: np.nan if t>C.expiry(i,c) else (p.at[t,c] if c in p.columns else np.nan)
        for t in p.index[p.index>end]:
            while t>=C.roll_date(i,held): held=C.next_in(held,H)
            f=C.next_in(held,H); c=C.prev_in(held,Q) if co<0 else C.next_in(held,Q); a=g(held,t); miss+=a!=a
            R.append({'DATETIME':t+pd.Timedelta(hours=23),'CARRY':g(c,t),'CARRY_CONTRACT':c,'PRICE':a,'PRICE_CONTRACT':held,'FORWARD':g(f,t),'FORWARD_CONTRACT':f})
        x=pd.DataFrame(R); cols=list(x); pd.concat([m[cols],x],ignore_index=True).to_csv(f'{out}{i}.csv',index=False); print('   ext days',len(x),str(x.DATETIME.iloc[-1])[:10],'held missing',miss,'carry na %.2f fwd na %.2f'%(x.CARRY.isna().mean(),x.FORWARD.isna().mean()),'last src',held,x.PRICE_CONTRACT.unique()[:4])
