"""Part: clean regular steps + plinth/plaza edge.
Heightfield on a rectilinear plan grid (shared edges => watertight, no T-junctions).
Built in tower-local frame (z up, x/y parallel to arcade faces); saved in COLMAP frame via frame()."""
import sys, json
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
import load
from common2 import frame
OUT = 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/'
RIN = 0.715            # inner boundary of the part (tucked 0.02 inside arcade outer faces at 0.735)
ROUT = 1.10            # outer plaza edge (half width)
ZB = -0.17             # underside
RHO = [0.735, 0.875, 0.925, 0.975, 1.025]            # landing edge, risers
ZL = [-0.075, -0.0925, -0.110, -0.1275, -0.145]      # landing, tread1..3, plaza
ZTHR = -0.0575         # threshold lip in the arcade bays (5th riser)
BAYS = [(0.0, 0.13), (0.372, 0.596)]                 # |t| ranges of open bays (survey)
JP = 0.22; JO = 0.11; JW = 0.004; JREC = 0.0         # slab pitch/offset, joint width, joint recess
JT = [JO + JP * k for k in range(4)]                 # 0.11 .33 .55 .77 (mirrored)
jts = sorted(set([-t for t in JT] + JT))
lines = set([RIN, ROUT] + RHO + [b for bb in BAYS for b in bb if b > 0] + [0.13])
for t in JT:
    lines |= {t - JW / 2, t + JW / 2}
lines = sorted(set(round(v, 6) for v in lines))
lines = sorted(set([-v for v in lines] + lines + [0.0]))
G = np.array(lines)
nI = len(G) - 1
cx = (G[:-1] + G[1:]) / 2
CX, CY = np.meshgrid(cx, cx, indexing='ij')
CH = np.maximum(abs(CX), abs(CY))
dom = (CH > RIN) & (CH < ROUT)


def band(c):
    if c < RHO[0]:
        return -1
    for k in range(4):
        if c < RHO[k + 1]:
            return k
    return 4


def in_bay(t):
    t = abs(t)
    return any(a <= t <= b for a, b in BAYS)


def in_joint(t):
    return any(abs(t - j) < JW / 2 + 1e-9 for j in jts)


top_base = {0: (199, 196, 189), 1: (194, 191, 184), 2: (194, 191, 184), 3: (194, 191, 184),
            4: (189, 185, 177), -1: (202, 199, 192)}
RISER = (176, 172, 165); SKIRT = (160, 156, 149); BOTTOM = (112, 110, 106)
H = np.zeros((nI, nI)); COL = np.zeros((nI, nI, 3))
rng = np.random.default_rng(5); slabvar = {}
for i in range(nI):
    for j in range(nI):
        if not dom[i, j]:
            continue
        x, y = CX[i, j], CY[i, j]
        c = CH[i, j]; b = band(c)
        rho_in = RHO[b] if b >= 0 else RHO[0]
        # butt rule: a y-side cell has |y|>|x| and |x|<rho_in ; everything else is an x-side cell (incl. corner squares)
        yside = (abs(y) > abs(x)) and (abs(x) < rho_in)
        if yside:
            t = x
        else:
            t = y
        if b == -1:
            z = ZTHR if in_bay(t) else ZL[0]
            jj = False
        else:
            z = ZL[b]
            jj = in_joint(t) and (True if yside else abs(t) < rho_in)
        sid = ('y' if yside else 'x', np.sign(y if yside else x), int(np.floor((t - JO) / JP + 1e-9)), b)
        if sid not in slabvar:
            slabvar[sid] = rng.uniform(0.975, 1.025)
        col = np.array(top_base[b], float) * slabvar[sid]
        if jj:
            col = col * 0.78
            z -= JREC
        H[i, j] = z
        COL[i, j] = np.clip(col, 0, 255)

V = []; Cc = []; TAG = []


def quad(p0, p1, p2, p3, nrm, col, tag):
    p = np.array([p0, p1, p2, p3], float)
    n = np.cross(p[1] - p[0], p[2] - p[0]) + np.cross(p[2] - p[0], p[3] - p[0])
    if n @ nrm < 0:
        p = p[::-1]
    V.append(p); Cc.append(col); TAG.append(tag)


for i in range(nI):
    for j in range(nI):
        if not dom[i, j]:
            continue
        x0, x1, y0, y1 = G[i], G[i + 1], G[j], G[j + 1]
        z = H[i, j]
        quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), np.array([0, 0, 1.]), COL[i, j], 'top_b%d' % band(CH[i, j]))
        quad((x0, y0, ZB), (x1, y0, ZB), (x1, y1, ZB), (x0, y1, ZB), np.array([0, 0, -1.]), BOTTOM, 'bottom')
        for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            ni, nj = i + di, j + dj
            inside = 0 <= ni < nI and 0 <= nj < nI
            ndom = inside and dom[ni, nj]
            if di == 1:
                xs = (x1, x1); ys = (y0, y1); nrm = np.array([1., 0, 0])
            elif di == -1:
                xs = (x0, x0); ys = (y0, y1); nrm = np.array([-1., 0, 0])
            elif dj == 1:
                xs = (x0, x1); ys = (y1, y1); nrm = np.array([0, 1., 0])
            else:
                xs = (x0, x1); ys = (y0, y0); nrm = np.array([0, -1., 0])
            if ndom:
                hn = H[ni, nj]
                if z > hn + 1e-9:
                    d = z - hn
                    if d > 0.004:
                        col = np.array(RISER, float); tg = 'riser'
                    else:
                        col = COL[i, j] * 0.85; tg = 'joint_wall'
                    quad((xs[0], ys[0], hn), (xs[1], ys[1], hn), (xs[1], ys[1], z), (xs[0], ys[0], z), nrm, col, tg)
            else:
                if inside and CH[ni, nj] <= RIN:
                    tg = 'inner_wall'
                else:
                    tg = 'skirt'
                zs = [ZB, ZL[0], z] if (tg == 'inner_wall' and z > ZL[0] + 1e-9) else [ZB, z]
                for za, zb in zip(zs[:-1], zs[1:]):
                    quad((xs[0], ys[0], za), (xs[1], ys[1], za), (xs[1], ys[1], zb), (xs[0], ys[0], zb), nrm, np.array(SKIRT, float), tg)

V = np.array(V); n = len(V)
Vl = V.reshape(-1, 3).astype(np.float32); Cl = np.repeat(np.array(Cc), 4, axis=0).astype(np.uint8)
q = 4 * np.arange(n)
Fl = np.concatenate([np.c_[q, q + 1, q + 2], np.c_[q, q + 2, q + 3]]).astype(np.int32)
tags = np.array(TAG); Ftag = np.concatenate([tags, tags])
key = np.round(Vl * 1e5).astype(np.int64)
uk, inv = np.unique(key, axis=0, return_inverse=True)
Fw = inv.ravel()[Fl]
e = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1)
ue, cnt = np.unique(e, axis=0, return_counts=True)
print('quads', n, 'tris', len(Fl), 'welded verts', len(uk), 'edges', len(ue), 'boundary', (cnt == 1).sum(), 'nonmanifold', (cnt > 2).sum())
de = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]).astype(np.int64)
dk = de[:, 0] * len(uk) + de[:, 1]
print('duplicate directed edges', len(dk) - len(np.unique(dk)))
vv = uk.astype(np.float64) / 1e5
a = vv[Fw]
vol = np.einsum('ij,ij->i', a[:, 0], np.cross(a[:, 1], a[:, 2])).sum() / 6
print('signed volume', vol)
np.save('part_local_V.npy', Vl); np.save('part_F.npy', Fl); np.save('part_C.npy', Cl); np.save('part_Ftag.npy', Ftag)
R, ce2 = frame(); R = np.asarray(R); print('det R', np.linalg.det(R))
Xw = (Vl.astype(np.float64) @ R + ce2)
hdr = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
       'property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n') % (len(Xw), len(Fl))
vd = np.zeros(len(Xw), np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')]))
vd['x'], vd['y'], vd['z'] = Xw[:, 0], Xw[:, 1], Xw[:, 2]
vd['r'], vd['g'], vd['b'] = Cl[:, 0], Cl[:, 1], Cl[:, 2]
fd = np.zeros(len(Fl), np.dtype([('n', 'u1'), ('i', '<i4', 3)])); fd['n'] = 3; fd['i'] = Fl
with open(OUT + 'part_steps.ply', 'wb') as f:
    f.write(hdr.encode()); f.write(vd.tobytes()); f.write(fd.tobytes())
print('wrote part_steps.ply')
