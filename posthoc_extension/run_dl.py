import dl,sys
from concurrent.futures import ThreadPoolExecutor as T
r=sys.argv[1]; 
with T(6) as p: list(p.map(dl.job,[(r,d) for d in dl.days]))
