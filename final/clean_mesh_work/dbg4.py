import numpy as np, open3d as o3d
H,W=200,300
intr=o3d.camera.PinholeCameraIntrinsic(W,H,300,300,150,100)
d=np.full((H,W),1.0037,np.float32); rgb=np.full((H,W,3),128,np.uint8)
for tc in [o3d.pipelines.integration.TSDFVolumeColorType.RGB8,o3d.pipelines.integration.TSDFVolumeColorType.NoColor]:
  vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=0.01,sdf_trunc=0.04,color_type=tc)
  rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb),o3d.geometry.Image(d),depth_scale=1.0,depth_trunc=3.0,convert_rgb_to_intensity=False)
  print(np.asarray(rgbd.depth).dtype,np.asarray(rgbd.depth).max())
  [vol.integrate(rgbd,intr,np.eye(4)) for _ in range(4)]
  print(len(vol.extract_point_cloud().points))
