"""ICE：棉花、柳橙汁每日結算快照。用法 ndl2.py <CT|OJ> [cost]"""
import sys,os,json,datetime as dt; sys.path.insert(0,'/tmp/w'); os.chdir('/tmp/w'); from db import *; from concurrent.futures import ThreadPoolExecutor as T; import zoneinfo
ET=zoneinfo.ZoneInfo('America/New_York'); U=dt.timezone.utc; r=sys.argv[1]
days=[d for d in (dt.date(2023,12,1)+dt.timedelta(i) for i in range(1125)) if d.weekday()<5 and d<dt.date(2026,12,29)]
fs=f'dbn2/sym_{r}.json'
if os.path.exists(fs): S=json.load(open(fs))
else:
    S={}
    for a,b in(('2023-12-01','2024-07-01'),('2024-07-01','2025-01-01'),('2025-01-01','2025-07-01'),('2025-07-01','2026-01-01'),('2026-01-01','2026-07-01'),('2026-07-01','2026-12-29')):
        x=res(dataset='IFUS.IMPACT',symbols=r+'.FUT',stype_in='parent',stype_out='instrument_id',start_date=a,end_date=b); S[a]=sorted(q for q in x['result'] if q.endswith('!') and '-' not in q)
    json.dump(S,open(fs,'w'))
key=lambda d:max(k for k in S if k<=str(d)); drift=json.load(open('dbn/drift.json')); fm='%Y-%m-%dT%H:%M:%S'
def win(d):
    v=drift.get(str(d))
    if v: t=dt.datetime.fromisoformat(v[0][:19]).replace(tzinfo=U); return (t-dt.timedelta(seconds=3)).strftime(fm),(t+dt.timedelta(seconds=5)).strftime(fm)
    t=dt.datetime(d.year,d.month,d.day,18,0,tzinfo=ET).astimezone(U); return (t-dt.timedelta(seconds=1)).strftime(fm),(t+dt.timedelta(seconds=5)).strftime(fm)
def kw(d): s,e=win(d); return dict(dataset='IFUS.IMPACT',symbols=','.join(S[key(d)]),stype_in='raw_symbol',schema='statistics',start=s,end=e)
def job(d):
    f=f'dbn2/{r}_{d}.csv'
    if os.path.exists(f): return
    import time
    for k in range(4):
        try: x=ts(**kw(d)); break
        except urllib.error.HTTPError as ex: x='ERR '+ex.read().decode()[:200]; time.sleep(1+2*k)
        except Exception as ex: x='ERR '+str(ex)
    L=x.split('\n'); open(f,'w').write('\n'.join(l for l in L if l.startswith(('ts_','ERR')) or (l and l.split(',')[10]=='3')))
if __name__=='__main__':
    if len(sys.argv)>2: print(r,{k:len(v) for k,v in S.items()},'est',len(days)*sum(get('metadata.get_cost',**kw(d)) for d in(dt.date(2024,4,16),dt.date(2025,6,17),dt.date(2026,8,18)))/3)
    else:
        with T(5) as p: list(p.map(job,days))
        print(r,len(days),'empty',[str(d) for d in days if open(f'dbn2/{r}_{d}.csv').read().count('\n')<1])
