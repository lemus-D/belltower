import sys; sys.path.insert(0,'v3'); sys.path.insert(0,'.')
import numpy as np, open3d as o3d
from common2 import *
R,ce2=frame(); D='../../splat/results/tower3/views_train/'
d=np.load(D+'cameras.npz'); T=d['norm_to_colmap']; print('det',np.linalg.det(T[:3,:3]), 'sizes',d['W'][[0,100,444]],d['H'][[0,100,444]])
dep=np.load(D+'depth_0048.npy'); print(dep.shape, dep.max())
q=np.load('qa_v3_cache.npz'); Y=q['Y'].astype(np.float64); F=q['F']
s=o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.core.Tensor(Y.astype(np.float32)),o3d.core.Tensor(F.astype(np.uint32)))
i=48; K=d['K'][i]; H,W=dep.shape; ys,xs=np.mgrid[2:H:4,2:W:4]; z=dep[ys,xs]; ok=z>0
sx=W/d['W'][i]; sy=H/d['H'][i]; print(sx,sy,K)
pc=np.stack([(xs-K[0,2]*sx)/(K[0,0]*sx)*z,(ys-K[1,2]*sy)/(K[1,1]*sy)*z,z],-1)
c2w=d['c2w'][i]; pw=pc@c2w[:3,:3].T+c2w[:3,3]; pm=((pw@T[:3,:3].T+T[:3,3])-ce2)@R.T
rad=np.linalg.norm(pm[...,:2],axis=-1); ok&=(rad<1.2)&(pm[...,2]>0.05)&(pm[...,2]<6.3)
P=pm[ok]; print(len(P)); dd=s.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
print('dist splat pts -> v3 pct',np.percentile(dd,[10,50,90]))
print('splat pts z range',np.percentile(P[:,2],[1,50,99]),'rad',np.percentile(np.linalg.norm(P[:,:2],axis=1),[1,50,99]))
