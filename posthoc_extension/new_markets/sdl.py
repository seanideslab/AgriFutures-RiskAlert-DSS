"""持有契約結算前五分鐘 bbo-1m。用法 sdl.py <INST> [cost]"""
import sys,os,json,datetime as dt,zoneinfo; sys.path.insert(0,'/tmp/w'); os.chdir('/tmp/w'); from db import *; from concurrent.futures import ThreadPoolExecutor as T; import pandas as pd,time
os.makedirs('dbn3',exist_ok=True); i=sys.argv[1]; ROOT=dict(CORN='ZC',SOYBEAN='ZS',WHEAT='ZW',COFFEE='KC',COCOA='CC',SUGAR11='SB')
END=dict(CORN=(14,15),SOYBEAN=(14,15),WHEAT=(14,15),COFFEE=(12,25),COCOA=(11,50),SUGAR11=(12,55))[i]; L='FGHJKMNQUVXZ'; ET=zoneinfo.ZoneInfo('America/New_York'); U=dt.timezone.utc
p=pd.read_csv(f'realrepo/outputs/live/panel/{i}.csv',index_col=0,parse_dates=True,low_memory=False).loc['2024-04':]; drift=json.load(open('dbn/drift.json')); fm='%Y-%m-%dT%H:%M:%S'; cme=ROOT[i][0]=='Z'
def kw(t):
    c=int(p.contract[t]); m=L[(c//100)%100-1]; y=c//10000; s=f'{ROOT[i]}{m}{y%10}' if cme else f'{ROOT[i]}  FM{m}00{y%100}!'
    e=dt.datetime(t.year,t.month,t.day,*END,tzinfo=ET).astimezone(U); v=None if cme else drift.get(str(t.date()))
    if v: e+=dt.datetime.fromisoformat(v[0][:19]).replace(tzinfo=U)-dt.datetime(t.year,t.month,t.day,18,0,tzinfo=ET).astimezone(U)
    return dict(dataset='GLBX.MDP3' if cme else 'IFUS.IMPACT',symbols=s,stype_in='raw_symbol',schema='bbo-1m',start=(e-dt.timedelta(minutes=5)).strftime(fm),end=(e+dt.timedelta(seconds=1)).strftime(fm))
def job(t):
    f=f'dbn3/{i}_{t.date()}.csv'
    if os.path.exists(f): return
    for k in range(4):
        try: x=ts(**kw(t)); break
        except urllib.error.HTTPError as ex: x='ERR '+ex.read().decode()[:200]; time.sleep(1+2*k)
        except Exception as ex: x='ERR '+str(ex)
    open(f,'w').write(x)
if __name__=='__main__':
    if len(sys.argv)>2: k=list(p.index[[20,300,600]]); print(i,kw(k[0])['symbols'],'est',len(p)*sum(get('metadata.get_cost',**kw(t)) for t in k)/3); print(ts(**kw(k[1]))[:900])
    else:
        with T(5) as e: list(e.map(job,p.index))
        n=[open(f'dbn3/{i}_{t.date()}.csv').read() for t in p.index]; print(i,len(n),'empty',sum(x.count('\n')<2 for x in n),'err',sum(x.startswith('ERR') for x in n))
