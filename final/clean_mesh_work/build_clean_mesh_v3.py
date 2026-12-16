"""Reproduce bell_tower_mesh_clean_v3.ply (v2 pipeline + fixes).  Run: python -P -E build_clean_mesh_v3.py   (uses v2/cache/s1.npz = M cleanup, stage 1 of v2)
  v3/s2_fill.py   floor; FLAT arcade roof deck (constrained Delaunay annulus at z=0.93); belfry arch back panels + planar holes CDT-filled; clip at the belfry rail top (z=4.545)
  v3/s4_smooth.py bilateral smoothing, plane snap, clock faces flattened + raised bezel ring, colour despeckle
  v3/s5_final.py  quadric decimation + MeshLab isotropic remesh (uniform ~7 mm vertices => no starburst colour smears), clock refinement, per-face brick colour match,
                  welded parametric top (v3/top.py: cap, urns, brick drum, 12 columns with capitals, entablature, slate cone, finial), export in the COLMAP frame
  v3/previews.py, v3/qa.py"""
import subprocess,sys,os
here=os.path.join(os.path.dirname(os.path.abspath(__file__)),'v3'); os.chdir(here)
for s,a in (('s2_fill.py',[]),('s4_smooth.py',['14']),('s5_final.py',['600000','0.0072'])):
    print('==',s,flush=True); subprocess.run([sys.executable,'-u','-P','-E',s]+a,check=True)
