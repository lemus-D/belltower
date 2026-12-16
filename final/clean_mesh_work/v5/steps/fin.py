import numpy as np, json
from PIL import Image
O='C:/Colmap/belltower_proj/final/clean_mesh_work/v5/'
a=Image.open('p_obl45.png'); b=Image.open('m_obl45.png'); c=Image.open('m_obl20.png')
def fit(im,w=2000): return im.resize((w,int(im.height*w/im.width)))
rows=[fit(a),fit(b),fit(c)]
H=sum(r.height for r in rows); out=Image.new('RGB',(2000,H),'white'); y=0
for r in rows: out.paste(r,(0,y)); y+=r.height
out.save(O+'part_steps_preview.png')
tags=np.load('part_Ftag.npy'); np.save(O+'part_steps_facetags.npy',tags)
Pv=np.load('part_local_V.npy')
print(np.unique(tags,return_counts=True))
meta={
 "part":"steps + plaza plinth","file":O+"part_steps.ply","frame":"COLMAP world (same as v4). local=(world-ce2)@R.T per v5/regions.json 'frame'; v5/load.py to_local()",
 "layout":"x,y,z float + red,green,blue uchar; faces 'list uchar int'; per-face-corner vertices (sharp colours); closed, outward-oriented, 0 boundary / 0 non-manifold edges (checked after welding by position)",
 "face_tags_file":O+"part_steps_facetags.npy","face_tags":"per-triangle string array aligned with PLY faces: top_b-1 (bay threshold lips), top_b0 (landing), top_b1..3 (treads), top_b4 (plaza apron), riser, joint_wall, skirt (outer edge), bottom, inner_wall",
 "tower_local_geometry":{"ring_inner_cheb":0.715,"arcade_outer_face_cheb":0.735,"landing_z":-0.075,"landing_cheb":[0.735,0.875],
   "risers_cheb":[0.875,0.925,0.975,1.025],"tread_z":[-0.0925,-0.110,-0.1275],"plaza_z":-0.145,"plaza_outer_half_width":1.10,"underside_z":-0.17,
   "bay_threshold_lip":{"z":-0.0575,"cheb":[0.715,0.735],"bay_abs_t_ranges":[[0,0.13],[0.372,0.596]],"note":"5th riser into the arcade; hidden-from-view equal to loggia floor level -0.0575. Delete tagged top_b-1 and matching riser faces if the arcade floor part uses a different level."},
   "slab_joints":"colour-only joints 0.004 wide, pitch 0.22 offset 0.11 along each side (no relief -> no T-junctions)"},
 "v4_replace_rule":{"frame":"tower-local (v4 verts via v5/load.py to_local)","delete_v4_triangles_where":"centroid cheb = max(|x|,|y|) >= 0.742 AND centroid z < -0.03",
   "count":299070,"of":1768034,
   "why":"covers captured steps, plaza and ragged ground skirt out to cheb ~1.12 plus the v4 ground underside sheet at z~-0.149; nothing else in v4 has cheb>=0.742 and z<-0.03 (cornice/balustrade are z>0.69; checked: only ~66 tiny lumps at cheb 0.745-0.763, z -0.045..-0.036, all inside the rule).",
   "left_in_place":"v4 pier/jamb tris at cheb 0.735-0.742 below z=-0.075 and the v4 under-arcade underside (cheb<0.742) stay; they end up inside the new solid ring (cheb>=0.715) and are hidden. Integrator may clip v4 piers at z=-0.075 or delete v4 tris with cheb in [0.715,0.742) and z<-0.075.",
   "mask_file":O+"steps/rep_mask.npy"},
 "weld":"Part inner boundary is a vertical wall at cheb 0.715 (tag inner_wall), 0.02 inside the arcade outer faces; it is internal once the arcade floor/foundation exists. To weld instead of overlap, delete inner_wall faces and bay-lip faces and bridge the open loop (cheb 0.715, z=-0.075/-0.0575) to the arcade floor part."
}
json.dump(meta,open(O+'part_steps_meta.json','w'),indent=1)
