import numpy as np, open3d as o3d
dv=np.load('qa_depth_v3.npz'); dm=np.load('qa_depth_mvs.npz')
pm=dv['pm'].astype(np.float64); diff=dv['diff']; vi=dv['vi']
# splat point positions pm (mesh frame). Compare radial position: splat surface radius vs mesh radius via closest points
Y=np.load('qa_v3_cache.npz')['Y']; F=np.load('qa_v3_cache.npz')['F']
s=o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.core.Tensor(Y.astype(np.float32)),o3d.core.Tensor(F.astype(np.uint32)))
sel=np.random.default_rng(0).choice(len(pm),400000,replace=False); P=pm[sel]
r=s.compute_closest_points(o3d.core.Tensor(P.astype(np.float32))); cp=r['points'].numpy(); off=cp-P; dist=np.linalg.norm(off,axis=1)
ok=dist<0.25; print('frac within .25',ok.mean(), 'mean offset (mesh-splat) vec',off[ok].mean(0).round(4),'median',np.median(off[ok],0).round(4))
rad_s=np.hypot(P[:,0],P[:,1]); rad_m=np.hypot(cp[:,0],cp[:,1])
for lo,hi in ((1.2,2.2),(2.2,3.2),(3.2,4.2),(0.1,0.85)):
    m=ok&(P[:,2]>=lo)&(P[:,2]<hi); print('z %.1f-%.1f radial offset mesh-splat med %.4f; splat-pt radius med %.3f mesh %.3f ; z offset med %.4f'%(lo,hi,np.median(rad_m[m]-rad_s[m]),np.median(rad_s[m]),np.median(rad_m[m]),np.median(off[m,2])))
# splat-surface radius per z by az octant: where does splat radius sit relative to mesh
