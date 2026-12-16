import sys; sys.path.insert(0,'.')
import numpy as np, open3d as o3d
from common2 import *; from meshlib import *
W_='C:/Colmap/belltower_proj/final/clean_mesh_work/'
R,ce2=frame(); X,C,F=read_mesh(W_+'bell_tower_mesh_clean_v3.ply'); Y=((X.astype(np.float64)-ce2)@R.T).astype(np.float32)
Q=Y[F]
for lo,hi in ((4.9,5.3),(5.3,5.8)):
    sel=np.nonzero((Q[:,:,2].min(1)>=lo)&(Q[:,:,2].max(1)<hi))[0]; Fb=F[sel]
    u=np.unique(Fb); rm=-np.ones(len(Y),np.int64); rm[u]=np.arange(len(u))
    m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y[u].astype(np.float64)),o3d.utility.Vector3iVector(rm[Fb]))
    P=np.asarray(m.get_self_intersecting_triangles()); print(lo,hi,len(P))
    ids=np.unique(P.ravel()); cz=Q[sel[ids]].mean(1); cr=np.hypot(cz[:,0],cz[:,1])
    print(' z hist',np.histogram(cz[:,2],bins=8)[0],np.histogram(cz[:,2],bins=8)[1].round(3)); print(' r hist',np.histogram(cr,bins=[0,0.03,0.1,0.2,0.22,0.25,0.3,0.4])[0])
    # adjacent (sharing a vertex) vs non-adjacent
    sh=0
    for a,b in P[:3000]:
        if len(set(Fb[a])&set(Fb[b]))>0: sh+=1
    print(' pairs sharing a vertex (of first 3000):',sh)
