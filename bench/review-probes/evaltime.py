import numpy as np, time
g=np.random.default_rng(0)
R=9000; nL=43; nS=33; M=nL+nS
lin=np.r_[np.ones(nL,bool),np.zeros(nS,bool)]
sz=g.integers(15,45,M).astype(float)
O=g.random((M,R)).astype(np.float32); P1=g.random((M,R)).astype(np.float32); P2=g.random((M,R)).astype(np.float32)
A=[g.random(M)<0.5 for _ in range(20)]
def cmean(X,w,m): ww=w[m]; return (ww[:,None]*X[m]).sum(0)/ww.sum()
def pear(a,b): a=a-a.mean(); b=b-b.mean(); return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
def endpoint(idx,ridx):
    o=O[idx][:,ridx]; p1=P1[idx][:,ridx]; p2=P2[idx][:,ridx]; w=sz[idx]; l=lin[idx]; out=[]
    for a in A:
        h=a[idx]; s=[]
        for sel in (h,~h):
            sc=~sel
            d=cmean(o,w,sel&l)-cmean(o,w,sel&~l); top=np.argpartition(-np.abs(d),2000)[:2000]
            do=cmean(o,w,sc&l)-cmean(o,w,sc&~l)
            s.append(pear(cmean(p1,w,sc&l)[top]-cmean(p1,w,sc&~l)[top],do[top])-pear(cmean(p2,w,sc&l)[top]-cmean(p2,w,sc&~l)[top],do[top]))
        out.append(np.mean(s))
    return np.mean(out)
t=time.time(); B=50
for b in range(B):
    idx=np.r_[g.choice(np.where(lin)[0],nL),g.choice(np.where(~lin)[0],nS)]; ridx=g.choice(R,R)
    endpoint(idx,ridx)
dt=(time.time()-t)/B
print(f"per replicate {dt*1000:.0f} ms; 10000 reps {dt*1e4/60:.1f} min")
