import sys, numpy as np, open3d as o3d
c=np.load('C:/Colmap/belltower_proj/splat/results/tower3/views_train/cameras.npz'); M=c['norm_to_colmap']; Mi=np.linalg.inv(M)
centre=c['centre'];up=c['up'];h_lo=float(c['h_lo']);h_hi=float(c['h_hi']);T=h_hi-h_lo;rad=float(c['rad'])
q=float(sys.argv[1]) if len(sys.argv)>1 else 0.08
d=np.load('fuseB_poisson_raw.npz'); X=d['X'];dens=d['dens'];F=d['F'];col=d['col'].astype(np.float32)
hh=np.empty(len(X),np.float32); rr=np.empty(len(X),np.float32)
for a in range(0,len(X),4_000_000):
    Q=(Mi[:3,:3]@X[a:a+4_000_000].T).T+Mi[:3,3]-centre; g=Q@up; hh[a:a+4_000_000]=g; rr[a:a+4_000_000]=np.linalg.norm(Q-np.outer(g,up),axis=1)
h=(hh-h_lo)/T
thr=np.quantile(dens,q); top=h>0.85
keep=((dens>=thr)|(top&(dens>=np.quantile(dens,0.01))))&(hh>=h_lo-0.06*T)&(hh<=h_hi+0.04*T)&(rr<=0.95*rad)
print('keep',keep.mean(),flush=True)
fk=keep[F].all(1); F=F[fk]; remap=-np.ones(len(X),np.int64); idx=np.nonzero(keep)[0]; remap[idx]=np.arange(len(idx))
F=remap[F]; used=np.unique(F); 
X=X[idx]; col=col[idx]
mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(X),o3d.utility.Vector3iVector(F.astype(np.int32)))
mesh.vertex_colors=o3d.utility.Vector3dVector(col.astype(np.float64)); del d,X,F,col,dens
print('trimmed',len(mesh.vertices),len(mesh.triangles),flush=True)
TARGET=int(sys.argv[2]) if len(sys.argv)>2 else 6000000
if len(mesh.triangles)>TARGET:
    mesh=mesh.simplify_vertex_clustering(float(sys.argv[3]) if len(sys.argv)>3 else 0.012); print('decimated',len(mesh.vertices),len(mesh.triangles),flush=True)
mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
cl,n,_=mesh.cluster_connected_triangles(); cl=np.asarray(cl); n=np.asarray(n)
print('clusters top',np.sort(n)[-6:])
mesh.remove_triangles_by_mask(n[cl]<0.01*n.max()); mesh.remove_unreferenced_vertices(); del cl
print('largest comps',len(mesh.vertices),len(mesh.triangles),flush=True)
X=np.asarray(mesh.vertices); Cc=(np.clip(np.asarray(mesh.vertex_colors),0,1)*255).astype(np.uint8); F=np.asarray(mesh.triangles).astype('<i4')
vt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])
vv=np.zeros(len(X),vt); vv['x'],vv['y'],vv['z']=X[:,0],X[:,1],X[:,2]; vv['r'],vv['g'],vv['b']=Cc.T
ft=np.dtype([('n','u1'),('i','<i4',3)]); ff=np.zeros(len(F),ft); ff['n']=3; ff['i']=F
with open('fuse_B_poisson.ply','wb') as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n".encode())
    f.write(vv.tobytes()); f.write(ff.tobytes())
print('wrote',len(X),len(F))
