import sys, numpy as np, open3d as o3d, open3d.core as o3c
from scipy.ndimage import median_filter, binary_dilation
from PIL import Image
R='C:/Colmap/belltower_proj/splat/results/tower3/'
VOX_DIV=float(sys.argv[1]) if len(sys.argv)>1 else 800
TRUNC=float(sys.argv[2]) if len(sys.argv)>2 else 4
RING=int(sys.argv[3]) if len(sys.argv)>3 else 0
STRIDE=int(sys.argv[5]) if len(sys.argv)>5 else 1
CAP=int(sys.argv[6]) if len(sys.argv)>6 else 250000
out=sys.argv[4] if len(sys.argv)>4 else 'fuse_A_tsdf.ply'
DISC=0.02
pf=np.load('profile.npz')
def rcap(h): return np.interp(h,pf['h'],pf['cap'])
c0=np.load(R+'views_train/cameras.npz')
centre=c0['centre']; up=c0['up']; rad=float(c0['rad']); h_lo=float(c0['h_lo']); h_hi=float(c0['h_hi']); M=c0['norm_to_colmap']
T=h_hi-h_lo; vox=T/VOX_DIV
print('vox',vox,'trunc',vox*TRUNC,'rad',rad,'T',T,flush=True)
dev=o3c.Device('CPU:0')
vbg=o3d.t.geometry.VoxelBlockGrid(('tsdf','weight','color'),(o3c.float32,o3c.float32,o3c.float32),((1),(1),(3)),vox,8,CAP,dev)
def run(V,idx_list,cam,fmt='04d'):
    K=cam['K']; c2w=cam['c2w']
    for n,i in enumerate(idx_list):
        W=int(cam['W'][i] if np.ndim(cam['W']) else cam['W']); H=int(cam['H'][i] if np.ndim(cam['H']) else cam['H'])
        Ki=K[i] if K.ndim==3 else K
        d=np.load(V+f'depth_{i:{fmt}}.npy').astype(np.float32)
        a=np.array(Image.open(V+f'alpha_{i:{fmt}}.png')); a=a if a.ndim==2 else a[...,0]
        rgb=np.array(Image.open(V+f'rgb_{i:{fmt}}.png').convert('RGB'))
        H,W=d.shape
        d[a<128]=0
        med=median_filter(d,size=3)
        disc=np.abs(d-med)>DISC*np.maximum(d,1e-6)
        d[d>2.5*rad]=0
        # crop to cylinder / height
        v,u=np.mgrid[0:H,0:W]
        p=np.stack([(u-Ki[0,2])/Ki[0,0]*d,(v-Ki[1,2])/Ki[1,1]*d,d],-1).reshape(-1,3)
        pw=p@c2w[i][:3,:3].T+c2w[i][:3,3]
        Q=pw-centre; h=Q@up; rr=np.linalg.norm(Q-np.outer(h,up),axis=1)
        bad=(rr>np.minimum(rcap(h),0.7*rad))|(h<h_lo-0.05*T)|(h>h_hi+0.03*T)
        bad=bad.reshape(H,W)|disc
        bad=binary_dilation(bad,iterations=2)
        d[bad]=0
        if (d>0).sum()<500: continue
        Kt=o3c.Tensor(np.asarray(Ki,np.float64)); E=o3c.Tensor(np.linalg.inv(c2w[i].astype(np.float64)))
        dt=o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(d[...,None],dtype=np.float32)))
        ct=o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(rgb,dtype=np.float32)))
        fc=vbg.compute_unique_block_coordinates(dt,Kt,E,1.0,2.5*rad,TRUNC)
        vbg.integrate(fc,dt,ct,Kt,E,1.0,2.5*rad,TRUNC)
        if n%25==0: print('view',n,'hash',vbg.hashmap().size(),flush=True)
run(R+'views_train/',range(0,len(c0['c2w']),STRIDE),c0)
if RING:
    c1=np.load(R+'views/cameras.npz'); run(R+'views/',range(80),c1,'03d')
tm=vbg.extract_triangle_mesh(weight_threshold=1.0)
print('hash',vbg.hashmap().size(),flush=True)
mesh=tm.to_legacy()
print('raw',len(mesh.vertices),len(mesh.triangles),flush=True)
X=np.asarray(mesh.vertices); Q=X-centre; h=Q@up
rr=np.linalg.norm(Q-np.outer(h,up),axis=1)
# arcade floor ~ h_lo+0.08T ; above: 0.55rad, near ground: 0.75rad
keep=(h>=h_lo-0.03*T)&(h<=h_hi+0.02*T)&((rr<=0.55*rad)|((h<h_lo+0.08*T)&(rr<=0.75*rad)))&(rr<=rcap(h)+0.008)
mesh.remove_vertices_by_mask(~keep)
cl,n,_=mesh.cluster_connected_triangles(); cl=np.asarray(cl); n=np.asarray(n)
print('clusters',sorted(n)[-5:])
mesh.remove_triangles_by_mask(n[cl]<0.005*len(cl)); mesh.remove_unreferenced_vertices()
mesh.remove_degenerate_triangles()
print('kept',len(mesh.vertices),len(mesh.triangles))
X=np.asarray(mesh.vertices); X=(M[:3,:3]@X.T).T+M[:3,3]
Cc=(np.clip(np.asarray(mesh.vertex_colors),0,1)*255).astype(np.uint8)
F=np.asarray(mesh.triangles).astype('<i4')
if np.linalg.det(M[:3,:3])<0: F=F[:,::-1]
vt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])
vv=np.zeros(len(X),vt); vv['x'],vv['y'],vv['z']=X[:,0],X[:,1],X[:,2]; vv['r'],vv['g'],vv['b']=Cc.T
ft=np.dtype([('n','u1'),('i','<i4',3)]); ff=np.zeros(len(F),ft); ff['n']=3; ff['i']=F
with open(out,'wb') as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n".encode())
    f.write(vv.tobytes()); f.write(ff.tobytes())
print('wrote',out)
