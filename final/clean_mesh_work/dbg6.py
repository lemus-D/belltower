import numpy as np, open3d as o3d
H,W=200,300
intr=o3d.camera.PinholeCameraIntrinsic(W,H,300,300,150,100)
rgb=np.full((H,W,3),128,np.uint8)
for name,d,ds in [('u16',np.full((H,W),1004,np.uint16),1000.0),('f32',np.full((H,W),1.004,np.float32),1.0)]:
  for pos in [np.eye(4)]:
    vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=0.01,sdf_trunc=0.04,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb),o3d.geometry.Image(d),depth_scale=ds,depth_trunc=3.0,convert_rgb_to_intensity=False)
    vol.integrate(rgbd,intr,np.eye(4))
    print(name,len(vol.extract_point_cloud().points),len(vol.extract_triangle_mesh().vertices))
