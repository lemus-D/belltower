"""fix1/clock.py - one clock dial as a closed CSG solid (manifold3d), canonical frame: X = screen right, Z = screen up,
Y = INTO the wall (proud features have y<0). Wall surface is y=0. Dial radius R=0.184. Time shown: 10:10 (hour hand just past 10,
minute hand on 2). build() -> (V (n,3), F (m,3), fid (m,), manifold); colour_of(fid) gives per-face colours."""
import sys; sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s3')
import numpy as np, manifold3d as M
from manifold3d import Manifold, CrossSection
import mlib
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
R = 0.184
R_COVER = 0.2415                      # covers the ragged brick-cut hole in the wall (max hole radius 0.2379)
I_BASE, I_BEZEL, I_DIAL, I_BLACK, I_HUB, I_GOLD, I_LIP = 0, 1, 2, 3, 4, 5, 6
I_RED0, I_OCH0 = 100, 1000
COLS = {I_BASE: (150, 142, 134), I_BEZEL: (214, 206, 190), I_DIAL: (238, 236, 228), I_BLACK: (24, 24, 27), I_HUB: (46, 46, 50),
        I_GOLD: (196, 164, 98), I_LIP: (196, 188, 172)}
# (x,y,z)->(x, -(base) - z, y) : extrusion along +z of a polygon in (x,y) becomes a slab proud of the wall from height `base`
def to_proud(m, base):
    return m.transform(np.array([[1, 0, 0, 0], [0, 0, -1, -base], [0, 1, 0, 0]], float))
def ang_poly(r0, r1, a0, a1, n=6):
    a = np.linspace(a0, a1, n)
    outer = [(r1 * np.sin(t), r1 * np.cos(t)) for t in a]; inner = [(r0 * np.sin(t), r0 * np.cos(t)) for t in a[::-1]]
    P = np.array(outer + inner)
    ar = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return P if ar > 0 else P[::-1]
def slab(poly, h0, h1, i):
    """polygon in (x,z) screen coords extruded from height h0 to h1 proud of the wall"""
    return mlib.tag(to_proud(Manifold.extrude(CrossSection([np.asarray(poly, float)]), h1 - h0), h0), i)
def disc(r, h0, h1, i, n=192):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False); return slab(np.c_[r * np.cos(t), r * np.sin(t)], h0, h1, i)
def ring(r0, r1, h0, h1, i, n=192):
    return disc(r1, h0, h1, i, n) - disc(r0, h0 - 1, h1 + 1, i, n)
def glyph(s, height, maxw):
    fp = FontProperties(fname='C:/Windows/Fonts/timesbd.ttf')
    tp = TextPath((0, 0), s, size=1, prop=fp); polys = tp.to_polygons(closed_only=True)
    allp = np.vstack(polys); x0, y0 = allp.min(0); x1, y1 = allp.max(0)
    sx = height / (y1 - y0); w = (x1 - x0) * sx; sxx = sx * min(1.0, maxw / w) * 0.88   # slightly condensed (tall, narrow numerals)
    out = []
    for p in polys:
        q = np.c_[(p[:, 0] - (x0 + x1) / 2) * sxx, (p[:, 1] - y0) * sx - height / 2]
        a = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        out.append(q if a > 0 else q[::-1])
    return out
def hand_poly(L, tail, hw_shaft, hw_spade, spade_c, spade_len, tip_hw):
    right = [(hw_shaft * 0.9, -tail), (hw_shaft * 2.0, -tail * 0.55), (hw_shaft, 0.0),
             (hw_shaft, spade_c - spade_len * 0.55), (hw_spade, spade_c - spade_len * 0.1), (hw_spade * 0.95, spade_c + spade_len * 0.05),
             (tip_hw * 1.8, spade_c + spade_len * 0.55), (tip_hw, L * 0.97), (0.0, L)]
    left = [(-x, z) for x, z in right[::-1] if x != 0.0]
    P = np.array(right + left)
    a = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return P if a > 0 else P[::-1]
def rot(P, ang):
    c, s = np.cos(ang), np.sin(ang); return P @ np.array([[c, -s], [s, c]])      # clockwise (as seen on screen) rotation by ang
def build(hour=10, minute=10):
    parts = []
    parts.append(disc(R_COVER, -0.026, 0.0004, I_BASE))
    gap = 0.0007
    def bricks(r0, r1, nb, phase, base_id, h1=0.0016, h0=0.0000):
        out = []; dth = 2 * np.pi / nb
        for j in range(nb):
            a0 = (j + phase) * dth; a1 = a0 + dth; ra = gap / 2 / (0.5 * (r0 + r1))
            out.append(slab(ang_poly(r0 + gap / 2, r1 - gap / 2, a0 + ra, a1 - ra, 4), h0, h1, base_id + j))
        return out
    parts += bricks(1.085 * R, 1.145 * R, 96, 0.0, I_RED0)
    parts += bricks(1.155 * R, 1.235 * R, 84, 0.0, I_OCH0)
    parts += bricks(1.235 * R, R_COVER, 84, 0.5, I_OCH0 + 100)
    # stone bezel: profile (radius, height) revolved about the dial axis
    prof = [(0.995 * R, 0.0), (1.080 * R, 0.0), (1.080 * R, 0.0034), (1.060 * R, 0.0050), (1.020 * R, 0.0050), (1.002 * R, 0.0036), (0.995 * R, 0.0036)]
    bez = Manifold.revolve(CrossSection([np.array(prof)]), 192)          # axis z, height along +z
    bez = to_proud(bez.rotate([90, 0, 0]).rotate([0, 0, 0]), 0.0) if False else bez
    # revolve gives (r, y_prof->z): rotate so profile-y (=height) maps to proud direction: z->(-y)
    bez = bez.transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0]], float))
    parts.append(mlib.tag(bez, I_BEZEL))
    parts.append(ring(0.955 * R, 1.002 * R, 0.0, 0.0024, I_LIP))
    hd = 0.0014
    parts.append(disc(0.9555 * R, -0.01, hd, I_DIAL))
    for m in range(60):
        big = (m % 5 == 0); w = np.pi / 60 * (0.52 if big else 0.40)
        parts.append(slab(ang_poly(0.895 * R, 0.950 * R, m * np.pi / 30 - w, m * np.pi / 30 + w, 2), hd - 0.0003, hd + 0.0010, I_BLACK))
    parts.append(ring(0.880 * R, 0.887 * R, hd - 0.0003, hd + 0.0006, I_BLACK))
    parts.append(ring(0.545 * R, 0.553 * R, hd - 0.0003, hd + 0.0006, I_GOLD))
    names = ['I', 'II', 'III', 'IIII', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']
    for h in range(1, 13):
        th = np.radians(30 * h); rm = 0.74 * R
        polys = glyph(names[h - 1], 0.24 * R, 0.30 * R)
        cs = CrossSection([rot(p, th) + np.array([rm * np.sin(th), rm * np.cos(th)]) for p in polys], M.FillRule.NonZero)
        parts.append(mlib.tag(to_proud(Manifold.extrude(cs, 0.0017), hd - 0.0003), I_BLACK))
    th_min = np.radians(6 * minute); th_hr = np.radians(30 * (hour % 12) + 0.5 * minute)
    def hand(L, tail, hws, hwp, sc, sl, tip, ang, z0, z1):
        P = rot(hand_poly(L, tail, hws, hwp, sc, sl, tip), ang)
        return mlib.tag(to_proud(Manifold.extrude(CrossSection([P]), z1 - z0), z0), I_BLACK)
    parts.append(hand(0.54 * R, 0.14 * R, 0.022 * R, 0.066 * R, 0.34 * R, 0.19 * R, 0.010 * R, th_hr, hd - 0.0003, hd + 0.0030))
    parts.append(hand(0.93 * R, 0.17 * R, 0.016 * R, 0.050 * R, 0.62 * R, 0.24 * R, 0.008 * R, th_min, hd + 0.0010, hd + 0.0044))
    parts.append(mlib.tag(to_proud(Manifold.cylinder(0.0063, 0.070 * R, 0.070 * R, 48), hd + 0.0010), I_HUB))
    parts.append(mlib.tag(to_proud(Manifold.cylinder(0.0020, 0.032 * R, 0.032 * R, 32), hd + 0.0050), I_HUB))
    U = Manifold.batch_boolean(parts, M.OpType.Add)
    ms = U.to_mesh()
    V = np.array(ms.vert_properties[:, :3], dtype=np.float64); F = np.array(ms.tri_verts, dtype=np.int64); fid = np.array(ms.face_id, dtype=np.int64)
    return V, F, fid, U
def colour_of(fid):
    out = np.zeros((len(fid), 3))
    for i in np.unique(fid):
        m = fid == i
        if i in COLS: c = np.array(COLS[i], float)
        elif I_RED0 <= i < I_OCH0:
            u = np.random.default_rng(1000 + int(i)).random(3); c = np.array([150, 84, 70]) * (1 + 0.14 * (u[0] - 0.5)) + 8 * (u[1] - 0.5)
        else:
            u = np.random.default_rng(5000 + int(i)).random(3); c = np.array([166, 126, 86]) * (1 + 0.16 * (u[0] - 0.5)) + np.array([10, 6, 0]) * (u[1] - 0.5)
            if u[2] < 0.12: c = c * 0.86
        out[m] = c
    return np.clip(out, 0, 255)
if __name__ == '__main__':
    import time; t0 = time.time()
    V, F, fid, U = build(); print('verts', len(V), 'tris', len(F), 'genus', U.genus(), 'vol', U.volume(), 'status', U.status(), round(time.time() - t0, 1))
    np.savez('clock_canon.npz', V=V, F=F, fid=fid)
