import sys, time
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/w'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
import colorize as cz, render_close as rc
t0 = time.time()
d = np.load('model_raw.npz'); V, F, fid = d['V'], d['F'].astype(np.int64), d['fid']
Cp = np.load('../steps/part_C.npy'); Fp = np.load('../steps/part_F.npy')
cls = cz.classify(V, F, fid, Cp)
V2, F2, fid2, cls2 = cz.refine(V, F, fid, cls)
print('refined', len(F2), time.time() - t0)
col = cz.colorize(V2, F2, fid2, cls2, Cp, Fp)
np.savez('model_col.npz', V=V2, F=F2, fid=fid2, cls=cls2, col=col)
print('colored', time.time() - t0)


def corner(Vx, Fx, Cx):
    return Vx[Fx].reshape(-1, 3).astype(np.float32), np.repeat(Cx, 3, axis=0), np.arange(len(Fx) * 3).reshape(-1, 3)


def shoot(name, Vx, Fx, Cx, views, W=1100):
    Vc, Cc, Fc = corner(Vx, Fx, Cx)
    ims = []
    for az, el, ce, hw, hh in views:
        cimg, gimg, dep = rc.render(Vc, Cc, Fc, az, el, ce, hw, hh, W, dens=25)
        ims.append(cimg)
    rc.saveimg(name, *ims)


shoot('r_a.png', V2, F2, col, [(0, 15, (0, 0.3, 0.35), 0.85, 0.55)])
shoot('r_b.png', V2, F2, col, [(40, 20, (0, 0.3, 0.45), 1.0, 0.7)])
# cutaway: drop everything with centroid y>0.30 and z<0.58 (opens +y half) and look from +y side
c, n, a = cz.tri_geom(V2, F2)
keep = ~((c[:, 1] > 0.30) & (c[:, 2] < 0.58) & (c[:, 2] > -0.16))
shoot('r_c.png', V2, F2[keep], col[keep], [(0, 25, (0, 0.2, 0.2), 0.85, 0.55)])
print('rendered', time.time() - t0)
