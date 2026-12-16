import sys; sys.path.insert(0,'.')
import numpy as np, trimesh
from meshlib import *
from scipy.spatial import cKDTree
d=np.load('../v2/cache/s1.npz'); Y,C,F=d['Y'],d['C'],d['F']
ZB=4.545
zmax=Y[F,2].max(1); zmin=Y[F,2].min(1)
low=zmax<=ZB; mix=(zmin<ZB)&(zmax>ZB)
print('low',low.sum(),'mix',mix.sum())
# slice mixed faces keeping z<ZB
sub=F[mix]; u=np.unique(sub); remap=-np.ones(len(Y),np.int64); remap[u]=np.arange(len(u))
V=Y[u].astype(np.float64); Fm=remap[sub]
print(trimesh.intersections.slice_faces_plane.__doc__[:600])
V2,F2=trimesh.intersections.slice_faces_plane(V,Fm,np.array([0,0,-1.0]),np.array([0,0,ZB]))
print(len(V2),len(F2),V2[:,2].max())
