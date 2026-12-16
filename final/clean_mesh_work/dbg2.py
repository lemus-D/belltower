import numpy as np, open3d as o3d
from PIL import Image
R='C:/Colmap/belltower_proj/splat/results/tower3/views_train/'
c=np.load(R+'cameras.npz')
i=300
d=np.load(R+f'depth_{i:04d}.npy'); rgb=np.array(Image.open(R+f'rgb_{i:04d}.png').convert('RGB'))
d=d[::2,::2].copy(); rgb=rgb[::2,::2]
Ki=c['K'][i]/2; Ki[2,2]=1;H,W=d.shape
intr=o3d.camera.PinholeCameraIntrinsic(W,H,Ki[0,0],Ki[1,1],Ki[0,2],Ki[1,2])
for vox in [0.0017,0.005,0.01]:
  for ct in [o3d.pipelines.integration.TSDFVolumeColorType.RGB8,o3d.pipelines.integration.TSDFVolumeColorType.NoColor]:
    vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=vox,sdf_trunc=vox*4,color_type=ct)
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),o3d.geometry.Image(np.ascontiguousarray(d)),depth_scale=1.0,depth_trunc=2.0,convert_rgb_to_intensity=False)
    vol.integrate(rgbd,intr,np.linalg.inv(c['c2w'][i]))
    m=vol.extract_triangle_mesh(); print(vox,ct,len(m.vertices), len(vol.extract_point_cloud().points))
