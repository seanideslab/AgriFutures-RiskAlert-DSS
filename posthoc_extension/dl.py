from db import *
import csv,io,json,os,datetime as dt,zoneinfo
from concurrent.futures import ThreadPoolExecutor as T
ET=zoneinfo.ZoneInfo('America/New_York'); U=dt.timezone.utc
days=[d for d in (dt.date(2023,4,1)+dt.timedelta(i) for i in range(1369)) if d.weekday()<5 and d<dt.date(2026,12,29)]
def syms(root):
    out={}
    for y in range(2023,2027):
        for a,b in((f'{y}-01-01',f'{y}-07-01'),(f'{y}-07-01',f'{y+1}-01-01')):
            if b<='2023-04-01': continue
            b=min(b,'2026-12-29')
            r=res(dataset='IFUS.IMPACT',symbols=root+'.FUT',stype_in='parent',stype_out='instrument_id',start_date=a,end_date=b)
            out[a]=(b,sorted(x for x in r['result'] if x.endswith('!') and '-' not in x))
    return out
S={r:syms(r) for r in('CC','KC','SB')}; json.dump(S,open('dbn/syms.json','w'))
def win(d): 
    t=dt.datetime(d.year,d.month,d.day,18,0,tzinfo=ET).astimezone(U); return (t-dt.timedelta(seconds=1)).strftime('%Y-%m-%dT%H:%M:%S'),(t+dt.timedelta(seconds=5)).strftime('%Y-%m-%dT%H:%M:%S')
def key(d): return f'{d.year}-01-01' if d.month<7 else f'{d.year}-07-01'
def job(a):
    r,d=a; f=f'dbn/{r}_{d}.csv'
    if os.path.exists(f): return
    s,e=win(d)
    for k in range(4):
        try:
            x=ts(dataset='IFUS.IMPACT',symbols=','.join(S[r][key(d)][1]),stype_in='raw_symbol',schema='statistics',start=s,end=e); break
        except urllib.error.HTTPError as ex:
            if ex.code in(429,500,502,503,504): import time; time.sleep(2+3*k); continue
            x='ERR '+ex.read().decode()[:200]; break
        except Exception as ex: x='ERR '+str(ex)
    open(f,'w').write('\n'.join(l for l in x.split('\n') if ',3,' in l or l.startswith(('ts_','ERR'))))
if __name__=='__main__':
    print({r:{k:len(v[1]) for k,v in S[r].items()} for r in S}, S['SB']['2024-01-01'][1][:4])
    c=0
    for r in S:
        for d in(dt.date(2024,4,16),dt.date(2025,12,16)):
            s,e=win(d); c+=get('metadata.get_cost',dataset='IFUS.IMPACT',symbols=','.join(S[r][key(d)][1]),stype_in='raw_symbol',schema='statistics',start=s,end=e)/2
    print('ICE est',c*len(days),len(days))
