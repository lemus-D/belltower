"""Brick palette for the clean shaft.  face_base(k) -> f(t, z, k, i, m) -> rgb of the brick (course i, brick index m)."""
import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np
from geom import *
REVEAL = np.array([92., 72., 68.])
BASE = np.array([132., 106., 102.])
_maps = {}


def lowfreq(k):
    """slowly varying per-face tone: smooth value noise (scale ~0.22 / 0.45) -> f(t,z) -> multiplier (3,).  Replaces the photo smears of v4."""
    if k in _maps: return _maps[k]
    def vn(t, z, sc, seed):
        a, b = t / sc, z / sc; ia, ib = int(np.floor(a)), int(np.floor(b)); fa, fb = a - ia, b - ib
        fa = fa * fa * (3 - 2 * fa); fb = fb * fb * (3 - 2 * fb)
        h = lambda i, j: hash01(i + 1000, j + 1000, seed * 7 + k)
        return (h(ia, ib) * (1 - fa) * (1 - fb) + h(ia + 1, ib) * fa * (1 - fb) + h(ia, ib + 1) * (1 - fa) * fb + h(ia + 1, ib + 1) * fa * fb) - 0.5
    def f(t, z):
        v = 0.10 * vn(t, z, 0.22, 1) + 0.08 * vn(t, z, 0.55, 2)
        return np.array([1 + v, 1 + 0.9 * v, 1 + 0.9 * v])
    _maps[k] = f
    return f


def face_base(k):
    lf = lowfreq(k)
    def f(t, z, kk, i, m):
        u1 = hash01(kk, i, m, 1); u2 = hash01(kk, i, m, 2); u3 = hash01(kk, i, m, 3); u4 = hash01(kk, i, m, 4)
        c = BASE * lf(t, z) * (1 + 0.16 * (u1 - 0.5)) + np.array([22 * (u2 - 0.5), 12 * (u3 - 0.5), 12 * (u3 - 0.5) + 6 * (u2 - 0.5)])
        if u4 < 0.10: c = c * 0.80
        elif u4 > 0.93: c = c + np.array([22, 16, 6])
        return np.clip(c, 0, 255)
    return f
