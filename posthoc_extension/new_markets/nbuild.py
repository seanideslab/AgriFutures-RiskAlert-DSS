import sys; sys.path.insert(0,'/tmp/w/newrepo/src'); import causal_chain as C,core,json
from concurrent.futures import ProcessPoolExecutor as X
def f(i): d,q=C.build(i); d.to_csv(f'{C.OUT}/{i}_v2.csv'); return i,q,d
if __name__=='__main__':
    with X(8) as e:
        for i,q,d in e.map(f,core.INST):
            s=d.dP.where(d.valued==1).ewm(span=35,min_periods=30).std().shift(); z=(d.dP/s).abs(); w=z[z>8].loc['2005':]
            q['forced_dates']=[x for x in q['forced_dates'] if x>='2005']; print(i,q,'max|ret| %.3f'%(d.dP/d.price.shift()).loc['2005':].abs().max(),'>8sd',{str(k.date()):(round(v,1),round(float(d.dP[k]),2),round(float(d.price[k]),2)) for k,v in w.items()})
