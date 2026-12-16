"""Build one detailed clock face (face-local frame: x=screen right, y=screen up, h=out of wall; wall surface at h=0,
dial radius R=0.184) and place four copies at the surveyed clock positions.  Triangle colours are flat per triangle
(with a mild baked directional shade), then vertices are welded where (pos,colour) agree.
Time shown: 10:10.   Output: part_clocks.ply (COLMAP frame) and part_clocks_local.ply (tower-local frame)."""
import sys, json
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v3')
import numpy as np
import mapbox_earcut as earcut
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from scipy.interpolate import PchipInterpolator
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties

R = 0.184
OUT = 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/'
LIGHT = np.array([-0.40, 0.50, 0.75]); LIGHT /= np.linalg.norm(LIGHT)
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- soup builder
class Soup:
    def __init__(self): self.T = []; self.C = []
    def tri(self, a, b, c, col):
        a, b, c = map(np.asarray, (a, b, c))
        n = np.cross(b - a, c - a); ln = np.linalg.norm(n)
        if ln < 1e-14: return
        n /= ln
        s = 0.62 + 0.38 * np.clip(n @ LIGHT / LIGHT[2], 0, 1.0)   # top (n=h) -> 1.0
        self.T.append(np.stack([a, b, c])); self.C.append(np.clip(np.asarray(col, float) * s, 0, 255))
    def tris(self, T, col):
        for t in T: self.tri(t[0], t[1], t[2], col)
    def arrays(self):
        T = np.array(self.T, np.float64).reshape(-1, 3); C = np.repeat(np.array(self.C), 3, axis=0)
        return T, C.astype(np.uint8)

def jit(col, a=6):
    # brightness-only jitter (keeps hue): a ~ percent*... scale
    return np.clip(np.asarray(col, float) * (1 + rng.normal(0, a/120.0)) + rng.normal(0, 1.5, 3), 0, 255)

def prism(soup, poly, h0, h1, col, bottom=True, side_col=None):
    """closed extrusion of shapely (multi)polygon from h0 to h1."""
    polys = [poly] if poly.geom_type == 'Polygon' else list(poly.geoms)
    for p in polys:
        if p.is_empty or p.area < 1e-12: continue
        p = orient(p, 1.0)
        rings = [np.array(p.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in p.interiors]
        V = np.concatenate(rings); ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = earcut.triangulate_float64(V.astype(np.float64), ends).reshape(-1, 3)
        for i, j, k in idx:
            a, b, c = V[i], V[j], V[k]
            if (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]) < 0: j, k = k, j; b, c = V[j], V[k]
            soup.tri((*a, h1), (*b, h1), (*c, h1), col)
            if bottom: soup.tri((*a, h0), (*c, h0), (*b, h0), col)
        sc = col if side_col is None else side_col
        for r in rings:
            n = len(r)
            for i in range(n):
                a = r[i]; b = r[(i+1) % n]
                if np.linalg.norm(b-a) < 1e-9: continue
                a0 = (*a, h0); b0 = (*b, h0); a1 = (*a, h1); b1 = (*b, h1)
                soup.tri(a0, b0, b1, sc); soup.tri(a0, b1, a1, sc)

def revolve(soup, prof, nseg, cols, theta0=0.0, theta1=2*np.pi):
    """prof: closed CCW polygon of (r,h) (material on the left); cols: colour per edge."""
    th = np.linspace(theta0, theta1, nseg + 1)
    P = np.array(prof, float); m = len(P)
    for e in range(m):
        (r0, h0), (r1, h1) = P[e], P[(e+1) % m]
        if abs(r0) < 1e-12 and abs(r1) < 1e-12: continue
        for s in range(nseg):
            t0, t1 = th[s], th[s+1]; tm = 0.5*(t0+t1)
            A = (r0*np.cos(t0), r0*np.sin(t0), h0); B = (r0*np.cos(t1), r0*np.sin(t1), h0)
            Cc = (r1*np.cos(t1), r1*np.sin(t1), h1); D = (r1*np.cos(t0), r1*np.sin(t0), h1)
            nout = np.array([(h1-h0)*np.cos(tm), (h1-h0)*np.sin(tm), -(r1-r0)])
            for (p, q, w) in ((A, B, Cc), (A, Cc, D)):
                nn = np.cross(np.subtract(q, p), np.subtract(w, p))
                if np.linalg.norm(nn) < 1e-15: continue
                if nn @ nout < 0: q, w = w, q
                soup.tri(p, q, w, cols[e])

def sector(r0, r1, a0, a1, n=5):
    """annular sector polygon (CCW) between radii r0<r1 and angles a0<a1."""
    t = np.linspace(a0, a1, n)
    outer = [(r1*np.cos(x), r1*np.sin(x)) for x in t]
    inner = [(r0*np.cos(x), r0*np.sin(x)) for x in t[::-1]]
    return Polygon(outer + inner)

# ---------------------------------------------------------------- numerals
FP = FontProperties(fname='C:/Windows/Fonts/timesbd.ttf')
def glyph_poly(text, sx):
    tp = TextPath((0, 0), text, size=1.0, prop=FP)
    rings = [Polygon(p) for p in tp.to_polygons(closed_only=True) if len(p) >= 3]
    rings = [r.buffer(0) for r in rings if r.area > 1e-9]
    rings.sort(key=lambda r: -r.area)
    # even-odd (holes = XOR)
    shape = None
    for r in rings: shape = r if shape is None else shape.symmetric_difference(r)
    # merge touching letters
    shape = shape.buffer(0)
    minx, miny, maxx, maxy = shape.bounds
    from shapely import affinity
    shape = affinity.translate(shape, -(minx+maxx)/2, -miny)           # centre in x, base at 0
    shape = affinity.scale(shape, sx, 1.0, origin=(0, 0))
    return shape, (maxy-miny)

NUM = ['XII', 'I', 'II', 'III', 'IIII', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI']   # hour 12,1,2,...,11

# ---------------------------------------------------------------- hands
def hand_poly(ctrl, tail, n=240):
    s = np.array([c[0] for c in ctrl]); w = np.array([c[1] for c in ctrl])
    f = PchipInterpolator(s, w)
    ss = np.linspace(s[0], s[-1], n); ww = np.maximum(f(ss), 0)
    top = [(a, b) for a, b in zip(ss, ww)]
    bot = [(a, -b) for a, b in zip(ss[::-1], ww[::-1])]
    pts = top + bot
    # drop duplicated tip
    out = []
    for p in pts:
        if not out or np.hypot(p[0]-out[-1][0], p[1]-out[-1][1]) > 1e-7: out.append(p)
    return Polygon(out).buffer(0)

MIN_CTRL = [(-0.22, 0.020), (-0.15, 0.030), (-0.05, 0.036), (0.05, 0.034), (0.18, 0.026), (0.40, 0.019), (0.50, 0.020),
            (0.55, 0.036), (0.60, 0.056), (0.645, 0.060), (0.69, 0.050), (0.75, 0.027), (0.85, 0.013), (0.95, 0.0)]
HR_CTRL = [(-0.19, 0.020), (-0.12, 0.030), (-0.03, 0.040), (0.06, 0.040), (0.18, 0.032), (0.30, 0.026), (0.35, 0.034),
           (0.40, 0.066), (0.45, 0.086), (0.50, 0.066), (0.55, 0.034), (0.60, 0.022), (0.66, 0.0)]

def rotate_to(poly, ang_cw_from_12):
    """hand drawn along +s; rotate so +s points at clock angle (cw from 12) in (x right, y up)."""
    from shapely import affinity
    # +s axis = +x initially -> want direction (sin a, cos a): rotation (ccw) by (90deg - a)
    return affinity.rotate(poly, 90.0 - ang_cw_from_12, origin=(0, 0))

# ---------------------------------------------------------------- build one clock
def build_clock():
    S = Soup()
    WHITE = (238, 237, 231); BLACK = (24, 24, 27); BEZEL = (206, 201, 188); DARKGAP = (60, 56, 52)
    MORTAR = (158, 140, 126)
    HD = 0.0020                       # dial plane height above wall
    HB = -0.0060                      # back of the slab, buried in the wall
    N = 720
    # --- dial slab (closed solid) with a thin white rim, bevelled
    prof = [(0, HB), (0.985*R, HB), (0.985*R, HD), (0, HD)]
    revolve(S, prof, N, [WHITE, WHITE, WHITE, WHITE])
    # --- dark gap (groove) between dial and bezel
    revolve(S, [(0.985*R, HB), (1.0*R, HB), (1.0*R, HD-0.0004), (0.985*R, HD-0.0004)], N, [DARKGAP]*4)
    # --- bezel ring standing proud (metal/stone) : stepped + chamfered profile
    pb = [(1.0*R, HB), (1.075*R, HB), (1.075*R, 0.0022), (1.062*R, 0.0042), (1.055*R, 0.0058), (1.018*R, 0.0058),
          (1.004*R, 0.0046), (1.0*R, 0.0046)]
    cb = [BEZEL, (150, 145, 135), (214, 209, 196), BEZEL, (222, 217, 204), (178, 173, 160), (110, 106, 98), (110, 106, 98)]
    revolve(S, pb, N, cb[:len(pb)])
    # --- mortar underlay behind the brick surround
    revolve(S, [(1.075*R, HB), (1.31*R, HB), (1.31*R, 0.0003), (1.075*R, 0.0003)], N, [MORTAR]*4)
    # --- rose rowlock course (small radial bricks) 1.083R..1.14R
    nb = 150; dA = 2*np.pi/nb; gap = 0.06*dA
    for i in range(nb):
        a0 = i*dA + gap/2; a1 = (i+1)*dA - gap/2
        c = jit((178, 104, 88), 9)
        prism(S, sector(1.083*R, 1.142*R, a0, a1, 3), -0.001, 0.0011 + rng.normal(0, 0.00012), c)
    # --- two courses of ochre/golden radial bricks 1.15R..1.30R (soldier+header)
    for (ra, rb, nbk, off) in ((1.150*R, 1.225*R, 118, 0.0), (1.230*R, 1.300*R, 124, 0.5)):
        dA = 2*np.pi/nbk; gap = 0.07*dA
        for i in range(nbk):
            a0 = (i+off)*dA + gap/2; a1 = (i+off+1)*dA - gap/2
            c = jit((190, 152, 100), 12)
            if rng.random() < 0.18: c = jit((168, 122, 84), 8)
            prism(S, sector(ra, rb - 0.0012, a0, a1, 3), -0.001, 0.0016 + rng.normal(0, 0.00015), c)
    TOP = HD
    t = 0.0011                          # raised paint/metal thickness
    # --- chapter ring: minute track, 60 dashes
    for m in range(60):
        a = np.pi/2 - m*np.pi/30
        half = 0.0215 if m % 5 else 0.0215
        p = sector(0.882*R, 0.955*R, a - np.pi/60*0.5, a + np.pi/60*0.5, 3)
        prism(S, p, TOP - 0.0003, TOP + t, BLACK)
    # thin inner cream/gold circle line
    ring = Polygon([(0.505*R*np.cos(x), 0.505*R*np.sin(x)) for x in np.linspace(0, 2*np.pi, 361)[:-1]]).difference(
        Polygon([(0.490*R*np.cos(x), 0.490*R*np.sin(x)) for x in np.linspace(0, 2*np.pi, 361)[:-1]]))
    prism(S, ring, TOP - 0.0003, TOP + 0.0005, (214, 190, 120))
    # --- Roman numerals, raised black, base toward centre, radially oriented
    from shapely import affinity
    hcap = 0.315*R
    for hr in range(12):
        txt = NUM[hr]
        # tangential stretch: wider for longer numerals (they fill the arc), but keep strokes slim
        g, gh = glyph_poly(txt, 0.36)                               # x-compressed Times Bold, then scale to cap height
        g = affinity.scale(g, hcap/gh, hcap/gh, origin=(0, 0))
        a_cw = hr * 30.0
        g = affinity.translate(g, 0, 0.525*R)                       # base radius
        g = affinity.rotate(g, -a_cw, origin=(0, 0))                # clockwise by a_cw
        prism(S, g, TOP - 0.0003, TOP + t, BLACK)
    # --- hands 10:10
    hour = rotate_to(affinity.scale(hand_poly(HR_CTRL, 0.19), R, R, origin=(0, 0)), 305.0)
    minu = rotate_to(affinity.scale(hand_poly(MIN_CTRL, 0.22), R, R, origin=(0, 0)), 60.0)
    prism(S, hour, TOP, TOP + 0.0030, BLACK)
    prism(S, minu, TOP, TOP + 0.0046, BLACK)
    # --- centre boss (dome) + brass cap
    rb = 0.075*R
    dome = [(0, TOP), (rb, TOP)]
    for k in range(1, 9):
        a = k/8*np.pi/2
        dome.append((rb*np.cos(a), TOP + 0.0075*np.sin(a)**0.8))
    revolve(S, dome, 96, [BLACK]*len(dome))
    cap = [(0, TOP+0.0070), (0.026*R, TOP+0.0070), (0.026*R, TOP+0.0083), (0.012*R, TOP+0.0090), (0, TOP+0.0090)]
    revolve(S, cap, 64, [(70, 66, 60)]*len(cap))
    return S.arrays()

def face_frames():
    d = json.load(open(OUT + 'regions.json'))['clocks']
    fr = []
    for c in d:
        n = np.array(c['normal_local'], float); n /= np.linalg.norm(n)
        up = np.array([0, 0, 1.0]); up = up - (up @ n)*n; up /= np.linalg.norm(up)
        right = np.cross(up, n); right /= np.linalg.norm(right)     # viewer outside: right x up = out
        fr.append((np.array(c['centre_local'], float), right, up, n, c['face']))
    return fr

def write_ply(p, X, C, F):
    VT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
    X = np.ascontiguousarray(X, np.float32); n = len(X)
    V = np.empty(n, VT); V['x'] = X[:, 0]; V['y'] = X[:, 1]; V['z'] = X[:, 2]
    V['r'] = C[:, 0]; V['g'] = C[:, 1]; V['b'] = C[:, 2]
    Fd = np.empty(len(F), np.dtype([('n', 'u1'), ('i', '<i4', 3)])); Fd['n'] = 3; Fd['i'] = F
    hdr = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n") % (n, len(F))
    with open(p, 'wb') as f: f.write(hdr.encode()); f.write(V.tobytes()); f.write(Fd.tobytes())

def weld(T, C):
    key = np.concatenate([np.round(T/2e-6).astype(np.int64), C.astype(np.int64)], 1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    first = np.zeros(len(u), np.int64); first[inv[::-1]] = np.arange(len(inv))[::-1]
    return T[first], C[first], inv.reshape(-1, 3)

if __name__ == '__main__':
    T, C = build_clock()
    print('one clock: tris', len(T)//3, 'face-local extents', T.min(0), T.max(0))
    np.savez(OUT + 'clk/clock_face_local.npz', T=T, C=C)
    from common2 import frame
    Rm, ce2 = frame()
    allX, allC, allF = [], [], []; off = 0
    for (c, r, u, n, face) in face_frames():
        X = c + T[:, :1]*r + T[:, 1:2]*u + T[:, 2:3]*n
        Xw, Cw, F = weld(X, C)
        # flip winding is not needed: local frame is right-handed, so is face frame
        allX.append(Xw); allC.append(Cw); allF.append(F + off); off += len(Xw)
    XL = np.concatenate(allX); CC = np.concatenate(allC); FF = np.concatenate(allF)
    write_ply(OUT + 'part_clocks_local.ply', XL, CC, FF)
    XW = XL.astype(np.float64) @ Rm + ce2
    write_ply(OUT + 'part_clocks.ply', XW, CC, FF)
    print('verts', len(XL), 'tris', len(FF), 'per clock', len(FF)//4)
