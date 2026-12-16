"""Shared geometry for v5 step 2 (tower-local frame, z up).  Shaft = 4 slightly leaning planes, face order +y,-x,-y,+x (clock order)."""
import sys, json
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/clk')
import numpy as np
V5 = 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/'
S2 = V5 + 's2/'
ZC = 1.14            # seam with the modelled stub / arcade (step 1)
ZT = 3.715           # seam with the v4 belfry balustrade (plain wall ends ~3.72)
ZL = 0.803           # first mortar line above the deck (deck top is at z=0.795; the old step-1 stub wall above it is replaced by the new wall)
HS = 0.003           # height of the thin 'bedding joint' strips at both seams
RECT = {'+x': 0.34741, '-x': 0.34888, '+y': 0.34987, '-y': 0.34631}      # plane offsets at z=ZC (same as step 1 stub)
NAMES = ['+y', '-x', '-y', '+x']
NV = [np.array(v, float) for v in ((0, 1, 0), (-1, 0, 0), (0, -1, 0), (1, 0, 0))]
RV = [np.cross([0, 0, 1.0], n) for n in NV]            # right = up x normal  (non-mirrored reading direction)
EZ = np.array([0, 0, 1.0])
_reg = json.load(open(V5 + 'regions.json'))
CLK = _reg['clocks']


def _slopes():
    sl = []
    for k in range(4):
        c = np.array(CLK[k]['centre_local']); s_c = NV[k] @ c
        sl.append((s_c - RECT[NAMES[k]]) / (c[2] - ZC))
    return sl
SLOPE = _slopes()


def s_of(k, z):
    # vertical (constant) below ZC like the step-1 stub, leaning above
    return RECT[NAMES[k]] + SLOPE[k] * (np.maximum(np.asarray(z), ZC) - ZC)


def t_range(k, z):
    """tangential extent of face k at height z (corner lines)."""
    return -s_of((k - 1) % 4, z), s_of((k + 1) % 4, z)


def P3(k, t, z, h=0.0):
    t = np.asarray(t, float); z = np.asarray(z, float); h = np.asarray(h, float)
    t, z, h = np.broadcast_arrays(t, z, h)
    return NV[k] * (s_of(k, z) + h)[..., None] + RV[k] * t[..., None] + EZ * z[..., None]


def tz_of(k, p):
    p = np.asarray(p, float); return p @ RV[k], p[..., 2], p @ NV[k] - s_of(k, p[..., 2])      # t, z, h


def hash01(*a):
    h = np.zeros(np.broadcast(*[np.asarray(x) for x in a]).shape, np.uint64) + np.uint64(88172645463325252)
    for x in a:
        h = h ^ (np.asarray(x).astype(np.int64).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
        h = (h ^ (h >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(32)))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


if __name__ == '__main__':
    print('slopes', SLOPE)
    for k in range(4):
        print(NAMES[k], 's(ZC)', s_of(k, ZC), 's(ZT)', s_of(k, ZT), 'corner t range at ZC', t_range(k, ZC), 'at ZT', t_range(k, ZT))
