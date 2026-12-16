"""Step 3, stage A: clean CSG model of the belfry stage (z 3.715 .. 4.545) + roof drum stub + corner urns.
Tower-local frame, z up.  The bottom ring (z=ZT) is the exact rectangle of the shaft's top seam loop, the top ring (z=Z0, 192-gon R=0.222)
is the exact base ring of the modelled cupola drum.  Output belfry_raw.npz (V float64, F int, fid uint) with the bottom and top caps removed
so that the boundary loops are exactly the two seam loops.
Materials: 0 brick recess, 1 stone, 2 pocket (dark), 3 back wall of balustrade panels, 4 drum brick."""
import sys, time
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s3')
import numpy as np
from mlib import *
t0 = time.time()
ID_BRICK, ID_STONE, ID_POCK, ID_BACK, ID_DRUM = 0, 1, 2, 3, 4
pr = np.load('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2/prep.npz')
hx1, hy1 = pr['us_P0'][0][0], pr['us_P0'][0][1]
hx0 = pr['us_P0'][-1][0]; hy0 = pr['us_P2'][0][1]
ZT = 3.715; Z0 = 4.545; ZDECK = 4.44
RD = 0.222; ND = 192
print('rect', hx0, hx1, hy0, hy1)

# ------------------------------------------------------------------ layout (kit frame: x = t along face, y = h outward, z)
PW = 0.064                        # pilaster / pier width (corner + mid)
PM0, PM1 = 0.1045, 0.1685        # mid pilaster t-range (t>0)
Z_BASE = 3.90                     # top of lower balustrade coping = opening floor
Z_SIDE_TOP = 4.19; FRM = 0.0115   # side opening top, frame width
ZS, RA, RAO = 4.195, 0.0903, 0.1045      # arch springing, inner / outer radius
Z_ST = 4.325                      # stage top (entablature bottom)
BRK = -0.010                      # brick recess depth
POCK = -0.14


def arch(r, zb, n=61):
    ang = np.linspace(0, np.pi, n)
    return [(-r, zb), (r, zb)] + [(r * np.cos(a), ZS + r * np.sin(a)) for a in ang]     # CCW polygon: bottom-left, bottom-right, over the arc


def build_kit(W):
    H = W / 2
    cuts, adds = [], []
    bays = [(PM1, H - PW), (-(H - PW), -PM1)]
    for a, b in bays + [(-PM0, PM0)]:                     # brick recesses (side bays + central bay)
        cuts.append(box(a, b, BRK, 0.05, Z_BASE, Z_ST, ID_BRICK))
    for a, b in bays:                                     # side bays: stone frame + pocket + plaque
        c = 0.5 * (a + b)
        cuts.append(box(a + FRM, b - FRM, POCK, 0.02, Z_BASE, Z_SIDE_TOP, ID_POCK))
        frame = box(a, b, -0.040, -0.003, Z_BASE, Z_SIDE_TOP + FRM, ID_STONE) - box(a + FRM, b - FRM, -0.1, 0.1, Z_BASE - 0.1, Z_SIDE_TOP, ID_POCK)
        adds.append(frame)
        adds.append(box(c - 0.026, c + 0.026, -0.012, -0.0055, 4.222, 4.298, ID_STONE))
    cuts.append(prism(arch(RA, Z_BASE), 'y', POCK, 0.02, ID_POCK))      # arch bay: pocket, band, keystone, roundels
    outer = prism(arch(RAO, Z_BASE), 'y', -0.040, -0.003, ID_STONE)
    adds.append(outer - prism(arch(RA, Z_BASE - 0.1), 'y', -0.1, 0.1, ID_POCK))
    adds.append(prism([(-0.0155, ZS + RA - 0.002), (0.0155, ZS + RA - 0.002), (0.0205, Z_ST), (-0.0205, Z_ST)], 'y', -0.040, 0.003, ID_STONE))
    for s in (-1, 1):
        adds.append(cyl_y(s * 0.074, 4.298, 0.018, -0.012, -0.004, ID_STONE, 40))
    for a, b in [(PM0 - 0.004, PM1 + 0.004), (-PM1 - 0.004, -PM0 + 0.004), (H - PW - 0.004, H + 0.005), (-H - 0.005, -(H - PW) + 0.004)]:
        adds.append(box(a, b, 0.0, 0.005, Z_ST - 0.027, Z_ST, ID_STONE))      # capitals
    panels = [(PM1, H - PW), (-PM0, PM0), (-(H - PW), -PM1)]
    for a, b in panels:                                   # lower balustrade: recessed panels (dark back wall)
        cuts.append(box(a, b, -0.045, 0.05, 3.80, 3.865, ID_BACK))
    return cuts, adds, panels


def bal_profile(h, scale):
    f = np.array([(0, 0), (0.0072, 0), (0.0072, 0.051), (0.0058, 0.077), (0.0085, 0.218), (0.0097, 0.346), (0.0085, 0.474), (0.0048, 0.603),
                  (0.0042, 0.705), (0.0060, 0.808), (0.0068, 0.859), (0.0068, 1.0), (0, 1.0)])
    return np.c_[f[:, 0] * scale, f[:, 1] * h]


def baluster(h, scale, n=14):
    return tag(Manifold.revolve(CrossSection([bal_profile(h, scale)]), n), ID_STONE)


W_Y = hx1 - hx0; W_X = hy1 - hy0
tcx = 0.5 * (hx0 + hx1); tcy = 0.5 * (hy0 + hy1)
FACES = [(0, W_Y, (tcx, hy1)), (90, W_X, (hx0, tcy)), (180, W_Y, (tcx, hy0)), (270, W_X, (hx1, tcy))]


def place(m, ang, pt):
    return rotz(m, ang).translate([pt[0], pt[1], 0])


core = box(hx0, hx1, hy0, hy1, ZT, ZDECK, ID_STONE)
allcuts = []; alladds = []
SOFF = 0.030; PIER = 0.058
lowb = baluster(0.067, 0.067 / 0.078); upb = baluster(0.053, 0.053 / 0.078)
for ang, W, pt in FACES:
    cuts, adds, panels = build_kit(W)
    H = W / 2
    for a, b in panels:                                   # lower balusters
        n = int(round((b - a) / 0.0215)); p = (b - a) / n
        for k in range(n):
            adds.append(lowb.translate([a + (k + 0.5) * p, -0.016, 3.799]))
    for a, b in [(PM0, PM1), (-PM1, -PM0)]:               # mid piers of the upper balustrade
        adds.append(box(a, b, -SOFF - PIER, -SOFF, ZDECK - 0.01, 4.532, ID_STONE))
        adds.append(box(a - 0.004, b + 0.004, -SOFF - PIER - 0.004, -SOFF + 0.004, 4.532, Z0, ID_STONE))
    cin = H - SOFF - PIER
    for a, b in [(PM1, cin), (-PM0, PM0), (-cin, -PM1)]:  # upper balusters
        n = int(round((b - a) / 0.0205)); p = (b - a) / n
        for k in range(n):
            adds.append(upb.translate([a + (k + 0.5) * p, -SOFF - 0.018, 4.462 - 0.001]))
    allcuts += [place(c, ang, pt) for c in cuts]; alladds += [place(a_, ang, pt) for a_ in adds]
print('kits', time.time() - t0)
core = core - union(allcuts)
print('core cut', time.time() - t0)


def bx(p, z0, z1, i=ID_STONE):
    return box(hx0 - p, hx1 + p, hy0 - p, hy1 + p, z0, z1, i)


def ring_(p0, p1, z0, z1, i=ID_STONE):
    return bx(p0, z0, z1, i) - bx(p1, z0 - 0.1, z1 + 0.1, i)


glob = []
for (z0, z1, p) in [(3.745, 3.762, 0.005), (3.762, 3.785, 0.011), (3.785, 3.80, 0.005), (3.865, 3.90, 0.005),
                    (Z_ST, 4.36, 0.004), (4.36, 4.405, 0.002), (4.405, 4.418, 0.010), (4.418, ZDECK, 0.016)]:
    glob.append(bx(p, z0, z1))
ob = -SOFF; ib = -SOFF - 0.036
glob.append(ring_(ob, ib, ZDECK - 0.01, 4.462)); glob.append(ring_(ob, ib, 4.515, 4.532))
for sx in (0, 1):
    for sy in (0, 1):
        xo = (hx1 - SOFF) if sx else (hx0 + SOFF); xi = xo - PIER if sx else xo + PIER
        yo = (hy1 - SOFF) if sy else (hy0 + SOFF); yi = yo - PIER if sy else yo + PIER
        x0_, x1_ = sorted((xo, xi)); y0_, y1_ = sorted((yo, yi))
        glob.append(box(x0_, x1_, y0_, y1_, ZDECK - 0.01, 4.532, ID_STONE))
        glob.append(box(x0_ - 0.004, x1_ + 0.004, y0_ - 0.004, y1_ + 0.004, 4.532, Z0, ID_STONE))
drum = tag(Manifold.cylinder(Z0 - ZDECK + 0.01, RD, RD, ND).translate([0, 0, ZDECK - 0.01]), ID_DRUM)
glob.append(drum)
URN = [(0.020, 0.0), (0.020, 0.008), (0.014, 0.010), (0.012, 0.022), (0.019, 0.035), (0.0255, 0.055), (0.0255, 0.075), (0.021, 0.092), (0.012, 0.104),
       (0.010, 0.110), (0.0135, 0.114), (0.0135, 0.122), (0.006, 0.128), (0.0075, 0.134)]
urn_prof = np.array([(0, -0.003)] + [(r, z) for r, z in URN] + [(0, 0.142)], float)
urn = tag(Manifold.revolve(CrossSection([urn_prof]), 24), ID_STONE)
for sx in (-1, 1):
    for sy in (-1, 1):
        glob.append(urn.translate([sx * 0.275, sy * 0.275, Z0]))
print('globals', time.time() - t0)
belfry = Manifold.batch_boolean([core] + alladds + glob, M.OpType.Add)
check(belfry, 'belfry')
ms = belfry.to_mesh()
V = np.array(ms.vert_properties[:, :3], np.float64); F = np.array(ms.tri_verts, np.int64); fid = np.array(ms.face_id, np.int64)
P0, P1, P2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
nrm = np.cross(P1 - P0, P2 - P0); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-30
rc = np.hypot(*(((P0 + P1 + P2) / 3)[:, :2].T))
capb = (np.abs(P0[:, 2] - ZT) < 1e-6) & (np.abs(P1[:, 2] - ZT) < 1e-6) & (np.abs(P2[:, 2] - ZT) < 1e-6) & (nrm[:, 2] < -0.99)
capt = (np.abs(P0[:, 2] - Z0) < 1e-6) & (np.abs(P1[:, 2] - Z0) < 1e-6) & (np.abs(P2[:, 2] - Z0) < 1e-6) & (nrm[:, 2] > 0.99) & (rc < RD + 1e-4)
print('caps removed', capb.sum(), capt.sum())
keep = ~(capb | capt)
np.savez('belfry_raw.npz', V=V, F=F[keep], fid=fid[keep])
print('done', int(keep.sum()), time.time() - t0)
