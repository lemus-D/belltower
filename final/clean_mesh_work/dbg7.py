import numpy as np, open3d as o3d, open3d.core as o3c
H,W=200,300
K=o3c.Tensor(np.array([[300,0,150],[0,300,100],[0,0,1]],np.float64))
d=np.full((H,W),1.004,np.float32); rgb=np.full((H,W,3),128,np.float32)
dev=o3c.Device('CPU:0')
vbg=o3d.t.geometry.VoxelBlockGrid(('tsdf','weight','color'),(o3c.float32,o3c.float32,o3c.float32),((1),(1),(3)),0.01,16,100000,dev)
depth=o3d.t.geometry.Image(o3c.Tensor(d[...,None])); color=o3d.t.geometry.Image(o3c.Tensor(rgb))
E=o3c.Tensor(np.eye(4))
for _ in range(2):
    fc=vbg.compute_unique_block_coordinates(depth,K,E,1.0,3.0,4.0)
    vbg.integrate(fc,depth,color,K,E,1.0,3.0,4.0)
t=vbg.attribute('tsdf').numpy(); w=vbg.attribute('weight').numpy()
print(t.shape,(w>0).sum(),t[w>0].min() if (w>0).any() else None,t[w>0].max() if (w>0).any() else None)
print(vbg.hashmap().size())
pc=vbg.extract_triangle_mesh(weight_threshold=0.5); print(pc.vertex.positions.shape)
