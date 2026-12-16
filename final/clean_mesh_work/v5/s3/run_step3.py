"""Reproduces v5/v5_step3.ply (= v5/bell_tower_mesh_clean_v5.ply) from v5/v5_step2.ply.
  belfry.py      manifold3d CSG of the new clean belfry stage (pilasters, arched + rectangular openings with stone frames and recessed pockets, keystones,
                 roundels, brick spandrels with stone plaques, 3-step entablature, lower + upper balustrades with turned balusters and piers, roof deck,
                 drum stub, 4 corner urns); bottom ring = exact shaft seam loop, top ring = exact cupola drum ring
  belfry_col.py  materials, running-bond brick panels (same grid + palette as the shaft), conformal refinement of the stone, procedural colours
  assemble3.py   v5_step2 minus old scanned belfry/rail/cap/urns + new belfry + cupola (stone recoloured to the common limestone tone); weld, T-junction repair
  post.py        close the 4 clock-hole loops behind the clocks, orientation check, write PLY (COLMAP frame, same layout as v4)
  Previews: s3/pv.py (close-ups), recon/mesh_preview.py (4-view);  diag: s2/diag.py"""
import subprocess, sys, os
D = os.path.dirname(os.path.abspath(__file__))
for s in ('belfry.py', 'belfry_col.py', 'assemble3.py', 'post.py'):
    subprocess.check_call([sys.executable, '-P', '-E', '-W', 'ignore', os.path.join(D, s)], cwd=D)
