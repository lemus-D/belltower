"""close-up previews of v5_step2.ply (triangle-rendered colour | shaded)"""
import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5"); sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np, load, render_close as rc, time
OUT = 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/'
path = sys.argv[1] if len(sys.argv) > 1 else OUT + 'v5_step2.ply'
tag = sys.argv[2] if len(sys.argv) > 2 else 'v5_step2'
which = sys.argv[3].split(',') if len(sys.argv) > 3 else None
X, C, F = load.read_ply(path); Y = load.to_local(X); F = F.astype(np.int64)
t0 = time.time()
def shot(name, az, el, ce, hw, hh, W, dens=40, both=True):
    if which and name not in which: return
    col, gry, dep = rc.render(Y, C, F, az, el, ce, hw, hh, W, dens=dens)
    col = col[:, ::-1].copy(); gry = gry[:, ::-1].copy()      # renderer is mirrored in x
    rc.saveimg(OUT + 'preview_%s_%s.png' % (tag, name), *((col, gry) if both else (col,)))
    print(name, round(time.time() - t0, 1))
if not which or 'tri4' in which:
    ims = []
    for az in (0, 90, 180, 270):
        col, gry, dep = rc.render(Y, C, F, az, 0, (0, 0, 3.2), 1.25, 3.6, 560, dens=6)
        ims.append(np.concatenate([col[:, ::-1], gry[:, ::-1]], 0))
    rc.saveimg(OUT + 'preview_%s_tri4.png' % tag, *ims); print('tri4', round(time.time() - t0, 1))
# az: 0 -> looks at +y face ; 90 -> -x ; 180 -> -y ; 270 -> +x  (FACE_AZ)
shot('face_py', 0, 0, (0, 0.33, 2.4), 0.40, 1.35, 700, dens=12)
shot('face_nx', 90, 0, (-0.33, 0, 2.4), 0.40, 1.35, 700, dens=12)
shot('windows_row1', 0, 0, (0, 0.33, 1.55), 0.25, 0.14, 1200)
shot('window_close', 0, 12, (-0.11, 0.33, 1.54), 0.07, 0.09, 1000, dens=80)
shot('window_oblique', 35, 15, (0.11, 0.33, 2.17), 0.09, 0.11, 1000, dens=80)
shot('corner_close', 45, 8, (0.34, 0.34, 2.0), 0.10, 0.12, 900, dens=80)
shot('clock_py', 0, 0, (-0.02, 0.333, 3.37), 0.30, 0.30, 1100, dens=60)
shot('clock_all', 0, 0, (0, 0.33, 3.4), 0.42, 0.42, 800, dens=30)
shot('seam_bottom', 20, 10, (0.0, 0.35, 0.85), 0.3, 0.12, 1300, dens=40)
shot('seam_top', 20, 10, (0.0, 0.33, 3.72), 0.3, 0.14, 1300, dens=40)
shot('top_corner', 45, 12, (0.34, 0.33, 3.72), 0.12, 0.12, 900, dens=60)
shot('base_py', 0, 6, (0, 0.33, 1.1), 0.40, 0.22, 1400, dens=50)
shot('louvre', 0, 10, (0, 0.33, 1.03), 0.12, 0.07, 1200, dens=100)
shot('base_nx', 90, 12, (-0.33, 0, 1.1), 0.40, 0.22, 1400, dens=50)
shot('base_flat', 0, 0, (0, 0.33, 0.95), 0.40, 0.15, 1400, dens=50)
shot('base_corner', 40, 25, (0.3, 0.3, 1.0), 0.25, 0.2, 1400, dens=60)
shot('deck_top2', 30, 55, (0.0, 0.3, 0.93), 0.35, 0.25, 1200, dens=60)
shot('bricks_macro', 0, 0, (0.1, 0.33, 2.0), 0.06, 0.06, 1000, dens=120)
