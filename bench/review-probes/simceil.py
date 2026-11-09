import numpy as np
def rowcorr(P,O):
    P=P-P.mean(0);O=O-O.mean(0);d=np.sqrt((P**2).sum(0)*(O**2).sum(0));r=np.full(P.shape[1],np.nan);ok=d>0;r[ok]=(P*O).sum(0)[ok]/d[ok];return r
g=np.random.default_rng(0)
for M in (35,80,200):
  for sd in (0.2,0.3):
    R=4000; base=g.beta(0.5,4,size=R)
    P=np.clip(base+sd*g.standard_normal((M,R))*np.sqrt(base),0.001,0.999)
    n=30
    O=g.binomial(n,P)/n
    rs=[]
    for s in range(20):
        a=g.binomial(15,P); b=g.binomial(n,P)  # approximate halves: draw full then split
        full=np.zeros((M,R));
    # proper halves: split full count via hypergeometric
    K=(O*n).round().astype(int); rh=[]
    for s in range(20):
        A=g.hypergeometric(K,n-K,15)/15; B=(K-A*15)/15; rh.append(rowcorr(A,B))
    rh=np.nanmean(rh,0); sb=2*rh/(1+rh); ceil=np.sqrt(np.clip(sb,0,None))
    true=rowcorr(P,O)
    ok=~np.isnan(true)&~np.isnan(ceil)
    print(M,sd,"rhalf %.2f"%np.nanmean(rh),"truth-obs mean %.3f med %.3f"%(true[ok].mean(),np.median(true[ok])),"ceil mean %.3f med %.3f"%(ceil[ok].mean(),np.median(ceil[ok])),"frac<=0 %.2f"%np.mean(rh<=0))
