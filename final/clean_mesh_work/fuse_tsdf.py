import sys, numpy as np, open3d as o3d
from scipy.ndimage import median_filter
from PIL import Image
V='C:/Colmap/belltower_proj/splat/results/tower3/views/'
VOX_DIV=float(sys.argv[1]) if len(sys.argv)>1 else 700
TRUNC=float(sys.argv[2]) if len(sys.argv)>2 else 4
DISC=float(sys.argv[3]) if len(sys.argv)>3 else 0.02
out=sys.argv[4] if len(sys.argv)>4 else 'tsdf_raw.ply'
c=np.load(V+'cameras.npz'); K=c['K']; c2w=c['c2w']; W=int(c['W']); H=int(c['H'])
centre=c['centre']; up=c['up']; rad=float(c['rad']); h_lo=float(c['h_lo']); h_hi=float(c['h_hi']); M=c['norm_to_colmap']
T=h_hi-h_lo; vox=T/VOX_DIV
print('vox',vox,'trunc',vox*TRUNC)
vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=vox,sdf_trunc=vox*TRUNC,
    color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
intr=o3d.camera.PinholeCameraIntrinsic(W,H,K[0,0],K[1,1],K[0,2],K[1,2])
for i in range(len(c2w)):
    d=np.load(V+f'depth_{i:03d}.npy').astype(np.float32)
    a=np.array(Image.open(V+f'alpha_{i:03d}.png')); a=a if a.ndim==2 else a[...,0]
    d[a<128]=0
    med=median_filter(d,size=3)
    d[(np.abs(d-med)>DISC*np.maximum(d,1e-6))]=0
    d[d>2.5*rad]=0
    rgb=np.array(Image.open(V+f'rgb_{i:03d}.png').convert('RGB'))
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),
        o3d.geometry.Image(d),depth_scale=1.0,depth_trunc=2.5*rad,convert_rgb_to_intensity=False)
    vol.integrate(rgbd,intr,np.linalg.inv(c2w[i]))
mesh=vol.extract_triangle_mesh()
print('raw',len(mesh.vertices),len(mesh.triangles))
X=np.asarray(mesh.vertices); Q=X-centre; h=Q@up
rr=np.linalg.norm(Q-np.outer(h,up),axis=1)
keep=(h>=h_lo-0.03*T)&(h<=h_hi+0.02*T)&((rr<=0.55*rad)|((h<0.0*T+h_lo+0.08*T)&(rr<=0.75*rad)))
mesh.remove_vertices_by_mask(~keep)
cl,n,_=mesh.cluster_connected_triangles(); cl=np.asarray(cl); n=np.asarray(n)
mesh.remove_triangles_by_mask(n[cl]<0.005*len(cl)); mesh.remove_unreferenced_vertices()
mesh.remove_degenerate_triangles()
print('kept',len(mesh.vertices),len(mesh.triangles))
X=np.asarray(mesh.vertices); X=(M[:3,:3]@X.T).T+M[:3,3]
Cc=(np.clip(np.asarray(mesh.vertex_colors),0,1)*255).astype(np.uint8)
F=np.asarray(mesh.triangles).astype('<i4')
vt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])
vv=np.zeros(len(X),vt); vv['x'],vv['y'],vv['z']=X[:,0],X[:,1],X[:,2]; vv['r'],vv['g'],vv['b']=Cc.T
ft=np.dtype([('n','u1'),('i','<i4',3)]); ff=np.zeros(len(F),ft); ff['n']=3; ff['i']=F
with open(out,'wb') as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n".encode())
    f.write(vv.tobytes()); f.write(ff.tobytes())
print('wrote',out)
