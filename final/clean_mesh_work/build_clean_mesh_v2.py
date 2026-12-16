"""Reproduce bell_tower_mesh_clean_v2.ply from recon/dense/meshed-clean.ply (M).  Run:  python -P -E build_clean_mesh_v2.py
Stages (all in v2/, each caches to v2/cache/*.npz; delete a cache file to force a rerun of that stage and later ones):
  s1_load.py          M -> tower frame (face-aligned, centred on the shaft); flat plaza floor, cut lawn; degenerate/non-manifold/floater removal
  s2_fill.py          close floor; bridge base-roof deck to the shaft foot; fill belfry deck (Delaunay); (real arch/belfry/column openings stay open)
  s2b_holes_sky.py    ear-clip tiny holes (<0.10 perimeter); repaint sky-coloured vertices by diffusing neighbouring surface colour (clock faces excluded)
  s3_spire.py         cut M above the cupola cornice (h=5.46), fit a cone to the non-sky spire points, build a closed cone + small finial welded to the cut loop
  s4_smooth.py        bilateral (normal-guided) smoothing with per-region strength, soft plane-snap of the 4 tapered shaft walls, cornice rim regularisation,
                      colour despeckle + edge-preserving colour denoise
  s5_final.py         quadric decimation to 1.5M triangles, colour resample, export to the COLMAP frame
Previews: full_preview.py (triangle-sampled 4-view) / ../cmp_render.py-style close-ups (v2/cmp_render2.py + v2/cmpMS.py)."""
import subprocess,sys,os
here=os.path.join(os.path.dirname(os.path.abspath(__file__)),'v2'); os.chdir(here)
for s,a in (('s1_load.py',[]),('s2_fill.py',[]),('s2b_holes_sky.py',[]),('s3_spire.py',[]),('s4_smooth.py',['14']),('s5_final.py',['1500000'])):
    print('==',s,flush=True); subprocess.run([sys.executable,'-u','-P','-E',s]+a,check=True)
