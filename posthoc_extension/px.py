import pandas as pd,glob,re,numpy as np,io
MON=dict(zip('FGHJKMNQUVXZ',range(1,13)))
ROOT={'CORN':'ZC','SOYBEAN':'ZS','WHEAT':'ZW','COFFEE':'KC','COCOA':'CC','SUGAR11':'SB'}
def load(i):
    r=ROOT[i]
    if r[0]=='Z':
        d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'/tmp/w/dbn/{r}_*.csv'))])
        d['date']=pd.to_datetime(d.ts_ref.str[:10]); d=d[d.symbol.str.fullmatch(r+r'[FGHJKMNQUVXZ]\d{1,2}')]
        def code(s,t):
            m=MON[s[2]]; y=s[3:]; 
            Y=int(y)+2000 if len(y)==2 else next(Y for Y in range(t.year-(0),t.year+10) if Y%10==int(y) and (Y>t.year or m>=t.month))
            return Y*10000+m*100
        k=d[['symbol','date']].drop_duplicates(); k['contract']=[code(s,t) for s,t in zip(k.symbol,k.date)]
        d=d.merge(k,on=['symbol','date']).sort_values('ts_event')
    else:
        L=[]
        for f in sorted(glob.glob(f'/tmp/w/dbn/{r}_2*.csv')):
            s=open(f).read()
            if s.startswith('ERR') or s.count('\n')<1: continue
            x=pd.read_csv(io.StringIO(s)); x['date']=pd.Timestamp(f[-14:-4]); L.append(x)
        d=pd.concat(L); e=d.symbol.str.extract(r'FM([A-Z])00(\d\d)!'); d['contract']=(2000+e[1].astype(int))*10000+e[0].map(MON)*100; d=d.sort_values('ts_event')
    return d[d.price>0].groupby(['date','contract']).price.last().unstack()
if __name__=='__main__':
    R='/tmp/w/extrepo/data/raw/multiple_prices_csv/'
    for i in ROOT:
        p=load(i); p.to_pickle(f'/tmp/w/dbn/{i}.pkl')
        same=(p.diff().abs().sum(axis=1)==0)&(p.notna().sum(axis=1)>3)
        m=pd.read_csv(R+i+'.csv',parse_dates=['DATETIME']); m['date']=m.DATETIME.dt.normalize(); m=m[(m.date>='2023-04-01')&(m.date.dt.dayofweek<5)]
        a=[]
        for c in('PRICE','CARRY','FORWARD'):
            x=m[m[c].notna()&m[c+'_CONTRACT'].notna()].groupby('date')[[c,c+'_CONTRACT']].last(); x.columns=['v','c']; x['leg']=c; a.append(x)
        a=pd.concat(a); a['c']=a.c.astype(int); a['db']=[p.at[t,c] if t in p.index and c in p.columns else np.nan for t,c in zip(a.index,a.c)]
        a['r']=a.db/a.v-1; h=a[a.leg=='PRICE']; H=h.dropna()
        print(i,'dates',len(p),p.index[0].date(),p.index[-1].date(),'dupdays',list(same[same].index.strftime('%y%m%d'))[:12],'\n  held overlap',len(h),'missing',h.db.isna().sum(),'|r|>0.5%% %.1f%%'%(100*(H.r.abs()>.005).mean()),'med %.4f%%'%(100*H.r.abs().median()),'mean r %.4f%%'%(100*H.r.mean()),'all legs %.1f%%'%(100*(a.r.dropna().abs()>.005).mean()), 'corr chg %.4f'%np.corrcoef(*H[H.c==H.c.shift()][['v','db']].pct_change(fill_method=None).dropna().T.values)[0,1])
