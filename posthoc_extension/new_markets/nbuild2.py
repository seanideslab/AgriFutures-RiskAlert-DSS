import sys; sys.path.insert(0,'/tmp/w/newrepo2/src'); import causal_chain as C,core,pandas as pd
from concurrent.futures import ProcessPoolExecutor as X
def f(i):
    d,q=C.build(i,end='2026-12-28',mp_file=f'/tmp/w/newrepo/data/live/{i}.csv'); d.to_csv(f'{C.OUT}/{i}_v2.csv'); o=pd.read_csv(f'/tmp/w/newrepo/data/processed/{i}_v2.csv',index_col=0,parse_dates=True); e=d.loc[:'2024-03-28']
    x=d.loc['2024-04':]; s=d.dP.where(d.valued==1).ewm(span=35,min_periods=30).std().shift(); return i,'paper same',bool((e.contract==o.contract).all() and (e.dP.fillna(0)-o.dP.fillna(0)).abs().max()<1e-9),'ext n',len(x),'unscorable',int(x.unscorable.sum()),'noquote',int((x.valued==0).sum()),'max z %.1f'%(x.dP/s.loc[x.index]).abs().max(),'maxret %.3f'%(x.dP/d.price.shift().loc[x.index]).abs().max()
if __name__=='__main__':
    with X(4) as e: [print(*r) for r in e.map(f,core.INST)]
