"""v5 integration step 1 -- reproduces v5/v5_step1.ply from v4 + v5/part_steps.ply.
Stages (all scripts live in v5/w/, run with cwd=v5/w):
  1. model.py          CSG (manifold3d): loggia/arcade shell, vault, arches, pilasters, keystones, roundels, entablature,
                       cornice, balustrade, roof deck, door recess, shaft stub (z 0.79..1.14) with row-4 windows + louvre panel,
                       unioned with the steps part  -> model_raw.npz   (closed manifold, 0 boundary edges)
  2. rend1.py          material classification, conformal edge-split refinement, procedural colours -> model_col.npz (+ test renders)
  3. assemble_full.py  (= assemble_p1.py + assemble_p2.py) clip v4 at z=1.14, snap its bottom band to the clean shaft rectangle,
                       split both seam loops at the union of their vertices, force identical seam colours, weld by (position, colour),
                       write v5/v5_step1.ply in the COLMAP frame
  4. validate.py       boundary / non-manifold / component check; prev.py renders close-ups.
"""
import subprocess, sys, os
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'w')
for s in ('model.py', 'rend1.py'):
    subprocess.check_call([sys.executable, '-P', '-E', s], cwd=W)
with open(os.path.join(W, 'assemble_full.py'), 'wb') as f:
    f.write(open(os.path.join(W, 'assemble_p1.py'), 'rb').read() + open(os.path.join(W, 'assemble_p2.py'), 'rb').read())
subprocess.check_call([sys.executable, '-P', '-E', 'assemble_full.py'], cwd=W)
subprocess.check_call([sys.executable, '-P', '-E', 'validate.py'], cwd=W)
