import numpy as np, open3d as o3d
from PIL import Image
R='C:/Colmap/belltower_proj/splat/results/tower3/views_train/'
c=np.load(R+'cameras.npz')
vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=0.0017,sdf_trunc=0.007,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
for i in [300,301,302,303]:
    d=np.load(R+f'depth_{i:04d}.npy'); rgb=np.array(Image.open(R+f'rgb_{i:04d}.png').convert('RGB'))
    print(rgb.shape,d.shape,rgb.dtype)
    Ki=c['K'][i];H,W=d.shape
    intr=o3d.camera.PinholeCameraIntrinsic(W,H,Ki[0,0],Ki[1,1],Ki[0,2],Ki[1,2])
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),o3d.geometry.Image(np.ascontiguousarray(d)),depth_scale=1.0,depth_trunc=2.0,convert_rgb_to_intensity=False)
    vol.integrate(rgbd,intr,np.linalg.inv(c['c2w'][i]))
    m=vol.extract_triangle_mesh(); print(i,len(m.vertices))
