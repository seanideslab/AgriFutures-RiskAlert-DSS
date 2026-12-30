from db import *
import sys
r,y=sys.argv[1:]; a={'2023':'2023-04-01'}.get(y,y+'-01-01'); b={'2026':'2026-12-29'}.get(y,str(int(y)+1)+'-01-01')
x=ts(dataset='GLBX.MDP3',symbols=r+'.FUT',stype_in='parent',schema='statistics',start=a,end=b)
L=x.split('\n'); h=L[0].split(','); k=h.index('stat_type')
open(f'dbn/{r}_{y}.csv','w').write('\n'.join([L[0]]+[l for l in L[1:] if l and l.split(',')[k]=='3' and '-' not in l.split(',')[-1] and ':' not in l.split(',')[-1]]))
