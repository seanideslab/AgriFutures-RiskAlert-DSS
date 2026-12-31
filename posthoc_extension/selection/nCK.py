import pickle,numpy as np
for m in('old','oldx','new','newx'):
    for k in('B3','rule','F'):
        Q=pickle.load(open(f'sel_{m}_{k}.pkl','rb')); out={}; nf={}; bind={}
        for Y,(L,b0s,b0r) in Q.items():
            A=[i for i,(p,z,_) in enumerate(L) if z['a_mean']>=.5]; R=[i for i in A if b0s['ann']-L[i][1]['ann']<=.01]
            f=lambda j:min(j,key=lambda i:L[i][1]['es95']) if j else None
            if f(A)!=f(R): out[Y]=(f(R),f(A))
            nf[Y]=len(R)
        print(m,k,'R!=N',out,'feasible count',nf, 'of',len(L))
