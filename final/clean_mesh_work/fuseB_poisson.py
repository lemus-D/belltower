import sys, numpy as np, open3d as o3d
DEPTH=int(sys.argv[1]) if len(sys.argv)>1 else 10
c=np.load('C:/Colmap/belltower_proj/splat/results/tower3/views_train/cameras.npz'); M=c['norm_to_colmap']
s=np.cbrt(abs(np.linalg.det(M[:3,:3]))); Mi=np.linalg.inv(M)
centre=c['centre'];up=c['up'];h_lo=float(c['h_lo']);h_hi=float(c['h_hi']);T=h_hi-h_lo;rad=float(c['rad'])
d=np.load('fuseB_union.npz'); P=d['P'].astype(np.float64);N=d['N'].astype(np.float64);C=d['C']
sel=np.random.default_rng(1).random(len(P))<float(sys.argv[2]) if len(sys.argv)>2 else np.ones(len(P),bool)
P=P[sel];N=N[sel];C=C[sel]
_Q=(Mi[:3,:3]@P.T).T+Mi[:3,3]-centre; _h=_Q@up; _r=np.linalg.norm(_Q-np.outer(_h,up),axis=1)
_k=(_h>=h_lo-0.06*T)&(_h<=h_hi+0.04*T)&(_r<=1.0*rad); P=P[_k];N=N[_k];C=C[_k]
pc=o3d.geometry.PointCloud(); pc.points=o3d.utility.Vector3dVector(P); pc.normals=o3d.utility.Vector3dVector(N); pc.colors=o3d.utility.Vector3dVector(C/255.)
print('pts',len(P),pc.get_axis_aligned_bounding_box(),flush=True)
mesh,dens=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc,depth=DEPTH,width=0,scale=1.1,linear_fit=False,n_threads=4)
dens=np.asarray(dens); print('poisson',len(mesh.vertices),len(mesh.triangles),flush=True)
X=np.asarray(mesh.vertices); Xs=(Mi[:3,:3]@X.T).T+Mi[:3,3]; Q=Xs-centre; h=(Q@up-h_lo)/T
rr=np.linalg.norm(Q-np.outer(Q@up,up),axis=1)
np.savez('fuseB_poisson_raw.npz',X=X,F=np.asarray(mesh.triangles),dens=dens,col=np.asarray(mesh.vertex_colors))
# density threshold, relaxed in top 15%
thr=np.quantile(dens,0.08)
top=h>0.85
keep=(dens>=thr)|(top&(dens>=np.quantile(dens,0.01)))
print('thr',thr,'keep',keep.mean())
mesh.remove_vertices_by_mask(~keep)
# crop: tower + plaza
X=np.asarray(mesh.vertices); Xs=(Mi[:3,:3]@X.T).T+Mi[:3,3]; Q=Xs-centre; hh=Q@up; rr=np.linalg.norm(Q-np.outer(hh,up),axis=1)
k2=(hh>=h_lo-0.06*T)&(hh<=h_hi+0.04*T)&(rr<=1.0*rad)
mesh.remove_vertices_by_mask(~k2)
cl,n,_=mesh.cluster_connected_triangles(); cl=np.asarray(cl); n=np.asarray(n)
mesh.remove_triangles_by_mask(n[cl]<0.01*len(cl)); mesh.remove_unreferenced_vertices(); mesh.remove_degenerate_triangles()
print('final',len(mesh.vertices),len(mesh.triangles),flush=True)
X=np.asarray(mesh.vertices); Cc=(np.clip(np.asarray(mesh.vertex_colors),0,1)*255).astype(np.uint8); F=np.asarray(mesh.triangles).astype('<i4')
vt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])
vv=np.zeros(len(X),vt); vv['x'],vv['y'],vv['z']=X[:,0],X[:,1],X[:,2]; vv['r'],vv['g'],vv['b']=Cc.T
ft=np.dtype([('n','u1'),('i','<i4',3)]); ff=np.zeros(len(F),ft); ff['n']=3; ff['i']=F
with open('fuse_B_poisson.ply','wb') as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n".encode())
    f.write(vv.tobytes()); f.write(ff.tobytes())
print('wrote')
