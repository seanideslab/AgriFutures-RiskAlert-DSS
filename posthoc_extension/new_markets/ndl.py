"""八種新商品 2024-03..2026-12 結算價（CME statistics 整段、ICE 每日 18:00 ET 快照）。先詢價。"""
import sys,os,json,datetime as dt,zoneinfo; sys.path.insert(0,'/tmp/w'); from db import *; from concurrent.futures import ThreadPoolExecutor as T
os.makedirs('/tmp/w/dbn2',exist_ok=True); ET=zoneinfo.ZoneInfo('America/New_York'); U=dt.timezone.utc
G={'ZM':'SOYMEAL','ZL':'SOYOIL','KE':'REDWHEAT','LE':'LIVECOW','GF':'FEEDCOW','HE':'LEANHOG'}
Q=[('2023-12-01','2024-07-01'),('2024-07-01','2025-01-01'),('2025-01-01','2025-07-01'),('2025-07-01','2026-01-01'),('2026-01-01','2026-07-01'),('2026-07-01','2026-12-29')]
def cme(a):
    r,(s,e)=a; f=f'/tmp/w/dbn2/{r}_{s}.csv'
    if os.path.exists(f): return
    L=ts(dataset='GLBX.MDP3',symbols=r+'.FUT',stype_in='parent',schema='statistics',start=s,end=e).split('\n'); k=L[0].split(',').index('stat_type')
    open(f,'w').write('\n'.join([L[0]]+[l for l in L[1:] if l and l.split(',')[k]=='3' and '-' not in l.split(',')[-1] and ':' not in l.split(',')[-1]]))
if __name__=='__main__':
    c=sum(T(6).map(lambda r:get('metadata.get_cost',dataset='GLBX.MDP3',symbols=r+'.FUT',stype_in='parent',schema='statistics',start=Q[0][0],end=Q[-1][1]),G)); print('CME cost',c)
    if c<3: list(T(8).map(cme,[(r,q) for r in G for q in Q]))
    print({r:sum(sum(1 for _ in open(f'/tmp/w/dbn2/{r}_{q[0]}.csv')) for q in Q) for r in G})
