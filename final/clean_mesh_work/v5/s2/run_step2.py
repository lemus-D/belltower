"""Reproduces v5/v5_step2.ply from v5/w/final_local.npz (= v5_step1 in the tower-local frame) + v5/part_clocks_local.ply.
  prep.py     split step 1 into LOW (arcade/steps, old stub clipped just above the deck, z=0.80) and UP (v4 belfry etc., clipped at z=3.715,
              bottom snapped to the clean leaning planes, rounded corners collapsed to crisp corner lines); extracts both seam loops
  wall.py     builds the brick shaft z=0.803..3.712: running-bond bricks (flat face + mortar ring), crisp corners, 3x2 windows per face
              + 4th-row windows (+y face: louvre panel), thin bedding-joint strips welded to the seam loops, holes for the 4 clocks
  assemble.py LOW + wall + UP + clocks, weld by (position, colour), T-junction repair, write COLMAP-frame PLY
  diag.py     watertightness report;  prev2.py  close-up previews"""
import subprocess, sys, os
D = os.path.dirname(os.path.abspath(__file__))
for s in ('prep.py', 'wall.py', 'assemble.py', 'diag.py'):
    subprocess.check_call([sys.executable, '-P', '-E', '-W', 'ignore', os.path.join(D, s)], cwd=D)
