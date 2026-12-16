import numpy as np, open3d as o3d
from PIL import Image
R='C:/Colmap/belltower_proj/splat/results/tower3/views_train/'
c=np.load(R+'cameras.npz')
i=300
d0=np.load(R+f'depth_{i:04d}.npy'); rgb=np.array(Image.open(R+f'rgb_{i:04d}.png').convert('RGB'))
d0=d0[::2,::2].copy(); rgb=rgb[::2,::2]
Ki=c['K'][i]/2; H,W=d0.shape
intr=o3d.camera.PinholeCameraIntrinsic(W,H,Ki[0,0],Ki[1,1],Ki[0,2],Ki[1,2])
for S in [1,10,100]:
    d=d0*S; E=np.linalg.inv(c["c2w"][i].astype(np.float64)); E[:3,3]*=S
    vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=0.0017*S,sdf_trunc=0.007*S,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),o3d.geometry.Image(np.ascontiguousarray(d)),depth_scale=1.0,depth_trunc=2.0*S,convert_rgb_to_intensity=False)
    vol.integrate(rgbd,intr,E)
    print(S,len(vol.extract_point_cloud().points))
print(intr.intrinsic_matrix)
