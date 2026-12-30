"""十四商品合併（描述性）：兩批日損益等權，8:6 加權。"""
import pandas as pd,numpy as np,sys; exec(open('/tmp/w/ntest.py').read().split("if __name__=='__main__':")[0])
a=pd.read_csv('/tmp/w/new_main.pkl.csv',index_col=0,parse_dates=True); b=pd.read_csv('/tmp/w/old_main.pkl.csv',index_col=0,parse_dates=True); D=((a*8).add(b*6,fill_value=0)/14).loc['2008':'2024-03-28']
print({k:round(100*V.es95(D[k]),3) for k in D},{k:round(V.es95(D[k])/D[k].std(),2) for k in D},len(D)); boot(D,PAIRS)
