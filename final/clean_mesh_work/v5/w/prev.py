import sys, time
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, load, render_close as rc
from PIL import Image
OUT = 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/'
path = sys.argv[1] if len(sys.argv) > 1 else OUT + 'v5_step1.ply'
tag = sys.argv[2] if len(sys.argv) > 2 else 'v5_step1'
which = sys.argv[3].split(',') if len(sys.argv) > 3 else None
X, C, F = load.read_ply(path)
Y = load.to_local(X)
F = F.astype(np.int64)
t0 = time.time()


def shot(name, az, el, ce, hw, hh, W, both=True, Fx=None, dens=34):
    if which and name not in which: return
    col, gry, dep = rc.render(Y, C, F if Fx is None else Fx, az, el, ce, hw, hh, W, dens=dens)
    rc.saveimg(OUT + 'preview_%s_%s.png' % (tag, name), *( (col, gry) if both else (col,)))
    print(name, time.time() - t0)


# 4 full views (triangle-rendered)
if not which or 'full' in which:
    ims = []
    for az in (0, 90, 180, 270):
        col, gry, dep = rc.render(Y, C, F, az, 0, (0, 0, 3.2), 1.25, 3.6, 560, dens=6)
        ims.append(np.concatenate([col, gry], 0))
    rc.saveimg(OUT + 'preview_%s_tri4.png' % tag, *ims)
    print('full', time.time() - t0)
shot('arcade_front', 0, 8, (0, 0.3, 0.3), 0.85, 0.6, 1400)
shot('arcade_corner', 40, 22, (0, 0.2, 0.35), 1.05, 0.75, 1400)
shot('arcade_side_arch', 20, 10, (0.48, 0.5, 0.2), 0.3, 0.3, 900)
shot('door_bay', 0, 4, (0, 0.5, 0.2), 0.3, 0.35, 900)
shot('steps_base', 50, 25, (0.5, 0.8, -0.1), 0.7, 0.4, 1400)
shot('deck_shaft_base', 35, 32, (0, 0, 1.0), 1.0, 0.7, 1400)
shot('deck_top', 0, 90, (0, 0, 0.9), 0.9, 0.9, 1100)
shot('seam', 20, 8, (0, 0.35, 1.1), 0.35, 0.3, 1000)
shot('windows_row4', 90, 6, (-0.3, 0, 1.0), 0.45, 0.22, 1100)
# underside
shot('underside', 30, -55, (0, 0, -0.1), 1.15, 1.0, 1100)
# interior cutaways
Yc = Y[F].mean(1)
keep = ~((Yc[:, 1] > 0.30) & (Yc[:, 2] < 0.58) & (Yc[:, 2] > -0.05))
shot('cutaway_front', 0, 28, (0, 0.2, 0.25), 0.85, 0.5, 1400, Fx=F[keep])
keep2 = ~((Yc[:, 2] > 0.58) & (Yc[:, 2] < 1.3) & (np.maximum(abs(Yc[:, 0]), abs(Yc[:, 1])) > 0.36))
shot('cutaway_vault', 25, 60, (0, 0.0, 0.2), 0.85, 0.7, 1400, Fx=F[keep2 & ~((Yc[:, 2] > 0.58))])
