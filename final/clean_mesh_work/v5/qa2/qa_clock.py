import numpy as np, scipy.sparse as sp, json
from scipy.sparse.csgraph import connected_components
d=np.load('loc.npz'); Y=d['Y'];C=d['C'];F=d['F']
# components on raw (colour-split) graph -> need position-based; use pw.npz
p=np.load('pw.npz'); P=p['P'];G=p['G'];vmap=p['vmap']; nv=len(P)
deg=(G[:,0]==G[:,1])|(G[:,1]==G[:,2])|(G[:,0]==G[:,2]); keepf=~deg; G2=G[keepf]; F2=F[keepf]
A=sp.coo_matrix((np.ones(len(G2)),(G2[:,0],G2[:,1])),shape=(nv,nv))+sp.coo_matrix((np.ones(len(G2)),(G2[:,1],G2[:,2])),shape=(nv,nv))
nc,lab=connected_components(A,directed=False); fl=lab[G2[:,0]]; fcnt=np.bincount(fl)
big=np.nonzero(fcnt==21782)[0]; print('clock comps',len(big))
reg=json.load(open('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/regions.json'))['clocks']
NV=[(0,1,0),(-1,0,0),(0,-1,0),(1,0,0)]
canon=[];cols=[]
for c in big:
    m=fl==c; vi=np.unique(F2[m]); pts=Y[vi]
    ctr=(pts.min(0)+pts.max(0))/2
    # nearest region
    k=int(np.argmin([np.linalg.norm(np.array(r['centre_local'])[:2]-ctr[:2]) for r in reg]))
    cl=np.array(reg[k]['centre_local']); n=np.array(reg[k]['normal_local']); n/=np.linalg.norm(n)
    r=np.cross([0,0,1.0],np.array(NV[k],float)); r-=n*(r@n); r/=np.linalg.norm(r); u=np.cross(n,r)
    M3=np.c_[r,-n,u]; loc=(pts-cl)@M3   # canonical coords
    order=np.lexsort((np.round(loc[:,2],6),np.round(loc[:,1],6),np.round(loc[:,0],6)))
    print('clock',k,'centre',cl.round(4),'normal',n.round(4),'nverts',len(vi),'canon bbox',loc.min(0).round(4),loc.max(0).round(4))
    canon.append(loc[order]); cols.append(C[vi][order])
    # wall surface at clock: outward coordinate: -(canon y)... y into wall: wall at y=0
for i in range(1,4):
    if canon[i].shape==canon[0].shape: print('clock',i,'vs 0 max vertex diff',np.abs(canon[i]-canon[0]).max(), 'colour diff max', np.abs(cols[i].astype(int)-cols[0].astype(int)).max())
    else: print('clock',i,'vertex count differs',canon[i].shape,canon[0].shape)
# hands: dark/black faces at r>0.03 in canonical frame with angle histogram (angle clockwise from 12)
L=canon[0]; Cc=cols[0]
r=np.hypot(L[:,0],L[:,2]); ang=(np.degrees(np.arctan2(L[:,0],L[:,2]))%360)
print('colour set sample'); u,cn=np.unique(Cc,axis=0,return_counts=True); 
for j in np.argsort(-cn)[:10]: print(u[j],cn[j])
from scipy.spatial import cKDTree
t0=cKDTree(canon[0])
for i in range(1,4):
    dd,ii=t0.query(canon[i]); print('clock',i,'NN dist to clock0: max',dd.max(),'p99',np.percentile(dd,99),' colour mismatch at NN',(np.abs(cols[i].astype(int)-cols[0][ii].astype(int)).max(1)>0).sum())
# hands
blk=(Cc[:,0]<60)
H=L[blk]; rr=np.hypot(H[:,0],H[:,2]); aa=np.degrees(np.arctan2(H[:,0],H[:,2]))%360
print('black verts',blk.sum(),'radius range',rr.min(),rr.max())
# hand = black verts with r<0.17 and front-most (y<-0.003) ; tip directions: for r>0.08 group by angle
for rlo,rhi in [(0.10,0.13),(0.13,0.17)]:
    m=(rr>rlo)&(rr<rhi)&(H[:,1]<-0.001); hist=np.histogram(aa[m],bins=36,range=(0,360))[0]
    print('r',rlo,rhi,'angles w/ black verts:',[(i*10,int(h)) for i,h in enumerate(hist) if h>0])
