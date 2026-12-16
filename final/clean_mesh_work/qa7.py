import sys,time; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work"); sys.path.insert(0,"C:/Colmap/belltower_proj/recon")
import numpy as np, open3d as o3d
from qa_common import *
import tower_frame as tf
c1,u1,r1=tf.tower_frame()
P,C,T=read_ply('bell_tower_mesh_clean_v2.ply')
ctr=P[T].mean(1); h=(ctr-c1)@u1
bands={'floor h<-0.10':(h<-0.10),'plaza/arcade 0-0.5':(h>=-0.1)&(h<0.5),'deck seam 0.5-1.1':(h>=0.5)&(h<1.1),'shaft 1.1-3.8':(h>=1.1)&(h<3.8),'belfry 3.8-5.0':(h>=3.8)&(h<5.0),'cornice+spire 5.0-6.3':(h>=5.0)}
for nm,m in bands.items():
    idx=np.where(m)[0]; 
    if len(idx)>400000: print(nm,'skip too big',len(idx)); continue
    sub=T[idx]; u,inv=np.unique(sub,return_inverse=True)
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(P[u]),o3d.utility.Vector3iVector(inv.reshape(-1,3)))
    t=time.time(); pr=np.asarray(mesh.get_self_intersecting_triangles())
    print(nm,'tris',len(idx),'self-intersecting pairs',len(pr),'time %.0fs'%(time.time()-t),flush=True)
    if len(pr):
        f=np.unique(pr.ravel()); cc=ctr[idx[f]]; print('   ctr mean',cc.mean(0).round(2),'h range %.2f..%.2f'%(h[idx[f]].min(),h[idx[f]].max()))
