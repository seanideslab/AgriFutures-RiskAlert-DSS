import pandas as pd,sys
sys.path.insert(0,'/tmp/w/newrepo/src'); import core,causal_chain
for i in core.INST:
    m=pd.read_csv(f'/tmp/w/newrepo/data/raw/multiple_prices_csv/{i}.csv',parse_dates=['DATETIME']); m=m[m.DATETIME>='2000']; d=m.dropna(subset=['PRICE']).assign(D=lambda x:x.DATETIME.dt.normalize()).groupby('D').last()
    y=d.groupby(d.index.year).size(); c=d.CARRY.notna().groupby(d.index.year).mean(); same=d.PRICE.diff().eq(0).groupby(d.index.year).mean(); gap=d.index.to_series().diff().dt.days
    print(i,'contracts',d.PRICE_CONTRACT.nunique(),'days<240:',{k:v for k,v in y.items() if v<240},'carry<.8:',{k:round(v,2) for k,v in c.items() if v<.8},'unch>.12:',{k:round(v,2) for k,v in same.items() if v>.12},'gap>7:',[(str(a.date()),int(b)) for a,b in gap[gap>7].items()])
