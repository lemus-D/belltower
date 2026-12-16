"""fix1/clock.py - one clock dial as a closed CSG solid (manifold3d), canonical frame: X = screen right, Z = screen up,
Y = INTO the wall (proud features have y<0). Wall surface is y=0. Dial radius R=0.184. Time shown: 10:10 (hour hand just past 10,
minute hand on 2). build() -> (V (n,3), F (m,3), fid (m,), manifold); colour_of(fid) gives per-face colours."""
import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s3")
import numpy as np, manifold3d as M
from manifold3d import Manifold, CrossSection
import mlib
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
R = 0.184
R_COVER = 0.2415                      # covers the ragged brick-cut hole in the wall (max hole radius 0.2379)
I_BASE, I_BEZEL, I_DIAL, I_BLACK, I_HUB, I_GOLD, I_LIP = 0, 1, 2, 3, 4, 5, 6
I_RED0, I_OCH0 = 100, 1000
I_HAND = 7
COLS = {I_BASE: (150, 142, 134), I_BEZEL: (214, 206, 190), I_DIAL: (238, 236, 228), I_BLACK: (16, 16, 18), I_HUB: (84, 82, 86), I_HAND: (58, 56, 62),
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
CH_I = None
def char_polys(ch, H, xs=0.55):
    fp = FontProperties(fname='C:/Windows/Fonts/timesbd.ttf')
    ref = TextPath((0, 0), 'I', size=1, prop=fp).to_polygons(closed_only=True); rp = np.vstack(ref); y0, y1 = rp[:, 1].min(), rp[:, 1].max()
    sy = H / (y1 - y0)
    tp = TextPath((0, 0), ch, size=1, prop=fp); polys = tp.to_polygons(closed_only=True); allp = np.vstack(polys)
    x0, x1 = allp[:, 0].min(), allp[:, 0].max()
    out = []
    for p in polys:
        q = np.c_[(p[:, 0] - x0) * sy * xs, (p[:, 1] - y0) * sy - H / 2]
        a = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]); out.append(q if a > 0 else q[::-1])
    return out, (x1 - x0) * sy * xs
def numeral(s, H, gap):
    parts = []; ws = []
    for ch in s:
        pl, w = char_polys(ch, H); parts.append(pl); ws.append(w)
    tot = sum(ws) + gap * (len(s) - 1); x = -tot / 2; out = []
    for pl, w in zip(parts, ws):
        for q in pl: out.append(q + np.array([x, 0.0]))
        x += w + gap
    mw = 0.29 * R
    if tot > mw:
        f = mw / tot; out = [q * np.array([f, 1.0]) for q in out]; tot = mw
    return out, tot
H_BEZ = 0.0075
def build(hour=10, minute=10):
    parts = []
    parts.append(disc(R_COVER, -0.026, 0.0004, I_BASE))
    gap = 0.0007
    def bricks(r0, r1, nb, phase, base_id, h1, h0=0.0000):
        out = []; dth = 2 * np.pi / nb
        for j in range(nb):
            a0 = (j + phase) * dth; a1 = a0 + dth; ra = gap / 2 / (0.5 * (r0 + r1))
            out.append(slab(ang_poly(r0 + gap / 2, r1 - gap / 2, a0 + ra, a1 - ra, 3), h0, h1, base_id + j))
        return out
    parts += bricks(1.090 * R, 1.150 * R, 72, 0.0, I_RED0, 0.0030)
    parts += bricks(1.160 * R, R_COVER, 72, 0.5, I_OCH0, 0.0026)
    prof = [(0.995 * R, 0.0), (1.085 * R, 0.0), (1.085 * R, 0.0050), (1.068 * R, 0.0068), (1.030 * R, 0.0075), (1.012 * R, 0.0062), (0.995 * R, 0.0055)]
    bez = Manifold.revolve(CrossSection([np.array(prof)]), 192)
    bez = bez.transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0]], float))
    parts.append(mlib.tag(bez, I_BEZEL))
    hd = 0.0014
    parts.append(disc(0.9955 * R, -0.01, hd, I_DIAL))
    parts.append(ring(0.972 * R, 0.995 * R, hd - 0.0003, hd + 0.0012, I_GOLD))          # thin gilt rim inside the bezel
    for m in range(60):
        big = (m % 5 == 0); w = np.pi / 60 * (0.60 if big else 0.42)
        parts.append(slab(ang_poly(0.895 * R, 0.945 * R, m * np.pi / 30 - w, m * np.pi / 30 + w, 2), hd - 0.0003, hd + 0.0020, I_BLACK))
    parts.append(ring(0.876 * R, 0.886 * R, hd - 0.0003, hd + 0.0016, I_BLACK))           # chapter ring (inner edge of the minute track)
    parts.append(ring(0.545 * R, 0.556 * R, hd - 0.0003, hd + 0.0014, I_GOLD))
    names = ['I', 'II', 'III', 'IIII', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']
    for h in range(1, 13):
        th = np.radians(30 * h); rm = 0.715 * R
        polys, tw = numeral(names[h - 1], 0.25 * R, 0.020 * R)
        cs = CrossSection([rot(p, th) + np.array([rm * np.sin(th), rm * np.cos(th)]) for p in polys], M.FillRule.NonZero)
        parts.append(mlib.tag(to_proud(Manifold.extrude(cs, 0.0034), hd - 0.0003), I_BLACK))
    th_min = np.radians(6 * minute); th_hr = np.radians(30 * (hour % 12) + 0.5 * minute)
    def hand(L, tail, hws, hwp, sc, sl, tip, ang, z0, z1):
        P = rot(hand_poly(L, tail, hws, hwp, sc, sl, tip), ang)
        return mlib.tag(to_proud(Manifold.extrude(CrossSection([P]), z1 - z0), z0), I_HAND)
    parts.append(hand(0.54 * R, 0.14 * R, 0.026 * R, 0.072 * R, 0.34 * R, 0.19 * R, 0.012 * R, th_hr, hd + 0.0030, hd + 0.0062))
    parts.append(hand(0.92 * R, 0.17 * R, 0.019 * R, 0.054 * R, 0.62 * R, 0.24 * R, 0.009 * R, th_min, hd + 0.0062, hd + 0.0098))
    parts.append(mlib.tag(to_proud(Manifold.cylinder(0.0105, 0.075 * R, 0.075 * R, 48), hd - 0.0005), I_HUB))
    parts.append(mlib.tag(to_proud(Manifold.cylinder(0.0030, 0.034 * R, 0.034 * R, 32), hd + 0.0095), I_GOLD))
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
            u = np.random.default_rng(1000 + int(i)).random(3); c = np.array([156, 88, 74]) * (1 + 0.05 * (u[0] - 0.5)) + 3 * (u[1] - 0.5)
        else:
            u = np.random.default_rng(5000 + int(i)).random(3); c = np.array([176, 134, 90]) * (1 + 0.05 * (u[0] - 0.5)) + np.array([4, 3, 0]) * (u[1] - 0.5)
        out[m] = c
    return np.clip(out, 0, 255)
if __name__ == '__main__':
    import time; t0 = time.time()
    V, F, fid, U = build(); print('verts', len(V), 'tris', len(F), 'genus', U.genus(), 'vol', U.volume(), 'status', U.status(), round(time.time() - t0, 1))
    np.savez('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2/clock_canon2.npz', V=V, F=F, fid=fid)
