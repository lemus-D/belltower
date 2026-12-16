import numpy as np, open3d as o3d
c=np.load('C:/Colmap/belltower_proj/splat/results/tower3/views_train/cameras.npz'); M=c['norm_to_colmap']; Mi=np.linalg.inv(M)
s=np.cbrt(abs(np.linalg.det(M[:3,:3]))); centre=c['centre'];up=c['up'];T=float(c['h_hi']-c['h_lo']);vox=T*s/1500
pf=np.load('profile.npz')
d=np.load('fuseB_sp_mv.npz'); sp=[d['sp0'],d['sp1'],d['sp2']]; mv=[d['mv0'],d['mv1'],d['mv2']]
keep=np.zeros(len(sp[0]),bool)
for a in range(0,len(keep),4_000_000):
    Q=(Mi[:3,:3]@sp[0][a:a+4_000_000].T.astype(np.float64)).T+Mi[:3,3]-centre; h=Q@up; rr=np.linalg.norm(Q-np.outer(h,up),axis=1)
    keep[a:a+4_000_000]=rr<=np.interp(h,pf['h'],pf['cap'])
print('splat keep',keep.mean(),keep.sum(),flush=True)
Cc=sp[2].astype(np.int16); sky=(Cc[:,2]>Cc[:,0]+10)&(Cc[:,2]>120); print('sky frac among kept',sky[keep].mean()); keep&=~sky
sp=[x[keep] for x in sp]
U=[np.concatenate([sp[i],mv[i]]) for i in range(3)]
pc=o3d.geometry.PointCloud(); pc.points=o3d.utility.Vector3dVector(U[0].astype(np.float64)); pc.normals=o3d.utility.Vector3dVector(U[1].astype(np.float64)); pc.colors=o3d.utility.Vector3dVector(U[2].astype(np.float64)/255)
del U
q=pc.voxel_down_sample(vox*1.5); P=np.asarray(q.points); N=np.asarray(q.normals); N=N/np.maximum(np.linalg.norm(N,axis=1),1e-9)[:,None]
print('union',len(P),flush=True)
np.savez('fuseB_union.npz',P=P.astype(np.float32),N=N.astype(np.float32),C=(np.clip(np.asarray(q.colors),0,1)*255).astype(np.uint8))
