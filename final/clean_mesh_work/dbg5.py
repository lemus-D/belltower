import numpy as np, open3d as o3d, open3d.core as o3c
H,W=200,300
K=o3c.Tensor(np.array([[300,0,150],[0,300,100],[0,0,1]],np.float64))
d=np.full((H,W),1.0,np.float32); rgb=np.full((H,W,3),128,np.uint8)
dev=o3c.Device('CPU:0')
vbg=o3d.t.geometry.VoxelBlockGrid(('tsdf','weight','color'),(o3c.float32,o3c.float32,o3c.float32),((1),(1),(3)),0.01,16,100000,dev)
depth=o3d.t.geometry.Image(o3c.Tensor(d[...,None]))
color=o3d.t.geometry.Image(o3c.Tensor(rgb.astype(np.float32)))
E=o3c.Tensor(np.eye(4))
fc=vbg.compute_unique_block_coordinates(depth,K,E,1.0,3.0,0.04)
print(fc.shape)
vbg.integrate(fc,depth,color,K,E,1.0,3.0,0.04)
m=vbg.extract_triangle_mesh(); print(m.vertex.positions.shape)
m=vbg.extract_triangle_mesh(weight_threshold=0.5); print('thr0.5',m.vertex.positions.shape)
