import dl,datetime as dt,os,json
from db import *
from concurrent.futures import ThreadPoolExecutor as T
miss=[d for d in dl.days if dt.date(2024,7,25)<=d<=dt.date(2024,9,20) and open(f'dbn/CC_{d}.csv').read().count('\n')<1]
def pr(d):
    t=dt.datetime(d.year,d.month,d.day,18,0,tzinfo=dl.ET).astimezone(dl.U)
    x=ts(dataset='IFUS.IMPACT',symbols='CC  FMZ0024!',stype_in='raw_symbol',schema='statistics',start=(t-dt.timedelta(minutes=70)).strftime('%Y-%m-%dT%H:%M:%S'),end=(t+dt.timedelta(minutes=5)).strftime('%Y-%m-%dT%H:%M:%S')).split('\n')
    s=[l for l in x if ',3,2,' in l and l.split(',')[10]=='3']; return d,(s[-1].split(',')[:2] if s else None)
with T(6) as p: r=dict(p.map(pr,miss))
for d,v in r.items(): print(d,v)
json.dump({str(d):v for d,v in r.items()},open('dbn/drift.json','w'))
def job(a):
    root,d=a; v=r[d]
    if not v: return
    t=dt.datetime.fromisoformat(v[0][:19]).replace(tzinfo=dl.U)
    x=ts(dataset='IFUS.IMPACT',symbols=','.join(dl.S[root][dl.key(d)][1]),stype_in='raw_symbol',schema='statistics',start=(t-dt.timedelta(seconds=2)).strftime('%Y-%m-%dT%H:%M:%S'),end=(t+dt.timedelta(seconds=4)).strftime('%Y-%m-%dT%H:%M:%S'))
    open(f'dbn/{root}_{d}.csv','w').write('\n'.join(l for l in x.split('\n') if l.startswith('ts_') or (l and l.split(',')[10]=='3')))
with T(6) as p: list(p.map(job,[(a,d) for a in dl.S for d in miss]))
