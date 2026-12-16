import numpy as np
d=np.load('base.npz'); V=d['V'];C=d['C'];F=d['F']
for name,c0,w,ax in (('+y',(-0.024,3.3716),(0,1),1),('-x',(-0.0055,3.3658),(-1,0),0),('-y',(0.0074,3.3667),(0,-1),1),('+x',(0.0151,3.3452),(1,0),0)):
    # u axis = horizontal in-plane coordinate
    ia=0 if ax==1 else 1  # horizontal in-plane index
    P=V; r=np.hypot(P[:,ia]-c0[0],P[:,2]-c0[1]); sgn=w[ax]
    off=P[:,ax]*sgn
    m=(r>0.30)&(r<0.45)&(off>0.30)&(off<0.40)
    v=off[m]; print(name,m.sum(),np.percentile(v,[5,25,50,75,95]).round(4))
    # per-z slope: fit off vs z
    A=np.c_[np.ones(m.sum()),P[m,2]-c0[1]]; sol=np.linalg.lstsq(A,np.where(v>np.percentile(v,50)-0.001,v,np.nan)[:],rcond=None) if False else None
    hi=v>np.percentile(v,60)
    sol=np.linalg.lstsq(np.c_[np.ones(hi.sum()),P[m,2][hi]-c0[1],P[m,ia][hi]-c0[0]],v[hi],rcond=None)[0]; print('  fit off=',sol.round(5))
