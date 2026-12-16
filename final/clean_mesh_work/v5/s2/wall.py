"""Stage 2: build the clean brick shaft wall (z=ZC..ZT) as a triangle soup:
 running-bond brick courses (each brick = flat face + coplanar mortar ring), crisp corners, exact rectangular window openings
 (stone lintel + sill, recessed frame + two glass panes), thin bedding-joint strips welded to the seam loops of stage 1.
 Output wall.npz : P (n,3,3) float64 local positions, C (n,3,3) float colours."""
import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np, time
from geom import *
import colors
t0 = time.time()
# ---------------------------------------------------------------- parameters
BL = 0.0268                       # brick length (stretcher + joint)
ZB0 = ZL; ZB1 = ZT - HS
NCOURSE = int(round((ZB1 - ZB0) / 0.0100)); H = (ZB1 - ZB0) / NCOURSE
G = 0.0006                        # half joint width
MIN_J = 0.006                     # min distance joint<->corner/keys
WIN_ZC = [1.542, 2.168, 2.798]    # opening centres (survey)
WIN_TC = [-0.110, 0.110]
OPEN_W, OPEN_H = 0.050, 10        # opening width / height in courses  (matches the row-4 windows of step 1)
LINT_W, SILL_W = 0.080, 0.064
FR = 0.004                        # sash/frame width
LV_SILL, LV_LINT, LV_FRAME, LV_GLASS = 0.005, 0.006, -0.017, -0.020
MORTAR = np.array([178., 170., 160.]); STONE = np.array([190., 182., 171.]); GLASSC = np.array([52., 66., 82.]); FRAMEC = np.array([200., 192., 176.])
CLK_CUT = 0.238
q9 = lambda x: np.round(np.asarray(x, float), 9)
print('courses', NCOURSE, 'H', H)
zline = lambda j: ZB0 + H * j
PHASE = [0.0031, 0.0117, 0.0063, 0.0152]

pr = np.load(S2 + 'prep.npz')
Yp = pr['Y']; Cp = pr['C']

# ---------------------------------------------------------------- soup helpers
SP = []; SC = []
def emit(tris, cols, nref):
    """tris (m,3,3); cols (3,) | (m,3) | (m,3,3); nref normal (3,).  Triangles are flipped to agree with nref; degenerate ones dropped."""
    tris = np.asarray(tris, float).reshape(-1, 3, 3)
    m = len(tris)
    cols = np.asarray(cols, float)
    if cols.ndim == 1: cols = np.broadcast_to(cols[None, None, :], (m, 3, 3))
    elif cols.ndim == 2: cols = np.repeat(cols[:, None, :], 3, 1)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    keep = np.linalg.norm(n, axis=1) > 1e-14
    flip = (n * np.asarray(nref)).sum(1) < 0
    tris = tris.copy(); cols = np.array(cols)
    tris[flip] = tris[flip][:, [0, 2, 1]]; cols[flip] = cols[flip][:, [0, 2, 1]]
    SP.append(tris[keep]); SC.append(cols[keep])

def zipper(A, B, pa, pb, ca=None, cb=None):
    """strip triangles between polylines A, B (point arrays) with monotone params pa, pb (optionally per-vertex colours)."""
    i = j = 0; na, nb = len(A), len(B); T = []; Cc = []
    while i < na - 1 or j < nb - 1:
        if i == na - 1: adv = 'B'
        elif j == nb - 1: adv = 'A'
        else: adv = 'A' if pa[i + 1] <= pb[j + 1] else 'B'
        if adv == 'A':
            T.append((A[i], A[i + 1], B[j]))
            if ca is not None: Cc.append((ca[i], ca[i + 1], cb[j]))
            i += 1
        else:
            T.append((A[i], B[j + 1], B[j]))
            if ca is not None: Cc.append((ca[i], cb[j + 1], cb[j]))
            j += 1
    return (np.array(T), np.array(Cc)) if ca is not None else np.array(T)

# ---------------------------------------------------------------- seam loops
def seam_pts(prefix, k):
    """exact seam points (local) of face k incl. both corner points, colours, t -- from prep.npz"""
    return pr[prefix + '_P%d' % k], pr[prefix + '_c%d' % k], pr[prefix + '_t%d' % k]

# ---------------------------------------------------------------- windows
class Win: pass
SPEC = {
 'win': dict(openW=0.050, openH=10, lintW=0.080, lintH=2, sillW=0.064, sillH=1, FR=0.004, lv=dict(sill=0.005, lint=0.006, frame=-0.017, glass=-0.020, slat=-0.017, back=-0.020),
             col=dict(sill=STONE, lint=STONE, frame=FRAMEC, glass=GLASSC, slat=FRAMEC, back=GLASSC)),
 'louv': dict(openW=0.118, openH=8, lintW=0.134, lintH=1, sillW=0.130, sillH=1, FR=0.004, lv=dict(sill=0.004, lint=0.004, frame=-0.002, glass=-0.014, slat=-0.006, back=-0.014),
             col=dict(sill=STONE, lint=STONE, frame=STONE, glass=np.array([40., 34., 32.]), slat=FRAMEC, back=np.array([40., 34., 32.]))),
}
wins = {k: [] for k in range(4)}
def add_win(k, kind, zc, tc):
    sp = SPEC[kind]; w = Win(); w.k = k; w.kind = kind; w.sp = sp; w.tc = tc
    jo = int(round((zc - sp['openH'] * H / 2 - ZB0) / H)); w.jo = jo
    w.i0 = jo - sp['sillH']; w.iop0 = jo; w.iop1 = jo + sp['openH']; w.i1 = jo + sp['openH'] + sp['lintH'] - 1   # rows: sill i0..jo-1, opening jo..iop1-1, lintel iop1..i1
    hw = [sp['lintW'] / 2, sp['sillW'] / 2, sp['openW'] / 2, sp['openW'] / 2 - sp['FR']]
    w.keys = q9(np.concatenate([[-hw[0], -hw[1], -hw[2], -hw[3], hw[3], hw[2], hw[1], hw[0]]]) + tc); w.keys = np.unique(w.keys)
    w.zb = zline(jo); w.zt = zline(w.iop1); FRr = sp['FR']
    if kind == 'win':
        zm = 0.5 * (w.zb + w.zt); w.extra = [w.zb + FRr, zm - FRr / 2, zm + FRr / 2, w.zt - FRr]
    else:
        n_sl = 6; pitch = (w.zt - w.zb - 2 * FRr) / n_sl; w.extra = [w.zb + FRr, w.zt - FRr]
        for q in range(n_sl): w.extra += [w.zb + FRr + q * pitch + 0.25 * pitch, w.zb + FRr + q * pitch + 0.75 * pitch]
    w.extra = sorted(w.extra)
    wins[k].append(w)
for k in range(4):
    for zc in WIN_ZC + [1.021]:
        if k == 0 and zc == 1.021: continue
        for tc in WIN_TC: add_win(k, 'win', zc, tc)
add_win(0, 'louv', 1.0285, 0.0)
for zc in WIN_ZC + [1.021]:
    jo = int(round((zc - 10 * H / 2 - ZB0) / H)); print('window row zc', zc, '-> opening z', zline(jo), zline(jo + 10))

def hole_interval(w, i):
    sp = w.sp
    if i < w.iop0: return q9(w.tc - sp['sillW'] / 2), q9(w.tc + sp['sillW'] / 2)
    if i < w.iop1: return q9(w.tc - sp['openW'] / 2), q9(w.tc + sp['openW'] / 2)
    return q9(w.tc - sp['lintW'] / 2), q9(w.tc + sp['lintW'] / 2)

def row_joints(k, i):
    off = 0.5 * (i % 2)
    tl, tr = t_range(k, zline(i) + H / 2)
    m = np.arange(int(np.floor((tl - PHASE[k]) / BL)) - 2, int(np.ceil((tr - PHASE[k]) / BL)) + 3)
    j = q9((m + off) * BL + PHASE[k])
    return j[(j > tl + MIN_J) & (j < tr - MIN_J)]

# ---------------------------------------------------------------- per-face construction
def build_face(k):
    n = NCOURSE
    cc = np.array(CLK[k]['centre_local']); tcl, zcl = cc @ RV[k], cc[2]
    ws = wins[k]
    J = [row_joints(k, i) for i in range(n)]
    for w in ws:
        for i in range(max(0, w.i0 - 1), min(n, w.i1 + 2)):
            J[i] = J[i][np.all(np.abs(J[i][:, None] - w.keys[None]) > MIN_J, 1)]
    segs = []
    for i in range(n):
        tl, tr = t_range(k, zline(i) + H / 2)
        cuts = sorted(hole_interval(w, i) for w in ws if w.i0 <= i <= w.i1)
        pts = [tl] + [c for ab in cuts for c in ab] + [tr]
        segs.append([(pts[q], pts[q + 1], q == 0, q + 2 >= len(pts)) for q in range(0, len(pts), 2)])
    XW = {}
    for w in ws:
        x = list(w.keys)
        for i in range(max(0, w.i0 - 1), min(n, w.i1 + 2)): x += list(J[i][(J[i] >= w.keys[0]) & (J[i] <= w.keys[-1])])
        XW[id(w)] = np.unique(q9(x))
    lines = []
    ls_P, ls_C, ls_t = seam_pts('ls', k); us_P, us_C, us_t = seam_pts('us', k)
    for j in range(n + 1):
        z = zline(j); tl, tr = t_range(k, z)
        v = [np.array([])]
        if j >= 1: v.append(J[j - 1])
        if j < n: v.append(J[j])
        for w in ws:
            if w.i0 <= j <= w.i1 + 1:
                v.append(XW[id(w)])
                v.append(np.array([c for i in (j - 1, j) if w.i0 <= i <= w.i1 for c in hole_interval(w, i)]))
        if j == 0: v.append(ls_t[1:-1])
        if j == n: v.append(us_t[1:-1])
        v = np.unique(q9(np.concatenate(v))); v = v[(v > tl + 1e-7) & (v < tr - 1e-7)]
        lines.append(np.concatenate([[tl], v, [tr]]))

    def side_zs(i, tedge):
        za, zb = zline(i), zline(i + 1); zs = [za, zb]
        for w in ws:
            if w.iop0 <= i < w.iop1 and (abs(tedge - (w.tc - w.sp['openW'] / 2)) < 1e-8 or abs(tedge - (w.tc + w.sp['openW'] / 2)) < 1e-8):
                zs += [e for e in w.extra if za + 1e-9 < e < zb - 1e-9]
        return sorted(zs)

    def between(j, x0, x1):
        v = lines[j][1:-1]; return v[(v > x0 + 1e-8) & (v < x1 - 1e-8)]

    nb = 0; ncut = 0
    base = colors.face_base(k)
    tlz = lambda z: t_range(k, z)[0]; trz = lambda z: t_range(k, z)[1]
    for i in range(n):
        za, zb = zline(i), zline(i + 1)
        for (a, b, lc, rc) in segs[i]:
            jj = J[i][(J[i] > a + 1e-9) & (J[i] < b - 1e-9)]
            bounds = np.concatenate([[a], jj, [b]])
            for q in range(len(bounds) - 1):
                x0, x1 = bounds[q], bounds[q + 1]
                cornerL = lc and q == 0; cornerR = rc and q == len(bounds) - 2
                lf = tlz if cornerL else (lambda z, x0=x0: x0)
                rf = trz if cornerR else (lambda z, x1=x1: x1)
                cs = [(lf(za), za), (rf(za), za), (lf(zb), zb), (rf(zb), zb)]
                if all(np.hypot(c[0] - tcl, c[1] - zcl) < CLK_CUT for c in cs): ncut += 1; continue
                gl = 0.0 if cornerL else G; gr = 0.0 if cornerR else G
                tb = np.concatenate([[lf(za)], between(i, x0, x1), [rf(za)]])
                tt = np.concatenate([[lf(zb)], between(i + 1, x0, x1), [rf(zb)]])
                zl_ = [za, zb] if cornerL else side_zs(i, x0)
                zr_ = [za, zb] if cornerR else side_zs(i, x1)
                OB = P3(k, tb, za); OT = P3(k, tt, zb)
                OL = P3(k, [lf(z) for z in zl_], zl_); OR = P3(k, [rf(z) for z in zr_], zr_)
                BLi = P3(k, lf(za + G) + gl, za + G); BRi = P3(k, rf(za + G) - gr, za + G); TRi = P3(k, rf(zb - G) - gr, zb - G); TLi = P3(k, lf(zb - G) + gl, zb - G)
                tmid = 0.5 * (x0 + x1)
                mi = int(np.floor((tmid - PHASE[k]) / BL - 0.5 * (i % 2)))
                bc = base(tmid, 0.5 * (za + zb), k, i, mi)
                emit(np.array([(BLi, BRi, TRi), (BLi, TRi, TLi)]), bc, NV[k])
                rings = [zipper(OB, np.array([BLi, BRi]), tb, [lf(za + G) + gl, rf(za + G) - gr]),
                         zipper(OT, np.array([TLi, TRi]), tt, [lf(zb - G) + gl, rf(zb - G) - gr])]
                if gl > 0: rings.append(zipper(OL, np.array([BLi, TLi]), zl_, [za + G, zb - G]))
                if gr > 0: rings.append(zipper(OR, np.array([BRi, TRi]), zr_, [za + G, zb - G]))
                for rg in rings: emit(rg, MORTAR, NV[k])
                nb += 1
    print(' face', NAMES[k], 'bricks', nb, 'cut for clock', ncut, round(time.time() - t0, 1))
    for w in ws: build_window(k, w, XW[id(w)])
    # transition strips (seam loop -> first / last mortar line); colours blend from the neighbouring part to mortar
    for (prefix, jline) in (('ls', 0), ('us', n)):
        Pm, Cm, tm = seam_pts(prefix, k)
        lt = lines[jline]; Bp = P3(k, lt, zline(jline))
        T, Cc = zipper(Pm, Bp, tm, lt, Cm, np.repeat(MORTAR[None], len(Bp), 0))
        emit(T, Cc, NV[k])

def build_window(k, w, xs):
    sp = w.sp; FRr = sp['FR']; LV = dict(sp['lv']); LV[None] = 0.0; COL = sp['col']
    zs = []
    for i in range(w.i0, w.i1 + 1):
        zs.append(zline(i))
        if w.iop0 <= i < w.iop1: zs += [e for e in w.extra if zline(i) + 1e-9 < e < zline(i + 1) - 1e-9]
    zs.append(zline(w.i1 + 1)); zs = np.array(zs); tc = w.tc
    zm = 0.5 * (w.zb + w.zt)

    def region(xm, zm_):
        i = int(np.floor((zm_ - ZB0) / H))
        if i < w.i0 or i > w.i1: return None
        d = abs(xm - tc)
        if i < w.iop0: return 'sill' if d < sp['sillW'] / 2 else None
        if i >= w.iop1: return 'lint' if d < sp['lintW'] / 2 else None
        if d >= sp['openW'] / 2: return None
        if d > sp['openW'] / 2 - FRr or zm_ < w.zb + FRr or zm_ > w.zt - FRr: return 'frame'
        if w.kind == 'win':
            return 'frame' if abs(zm_ - zm) < FRr / 2 else 'glass'
        j = int(np.floor((zm_ - w.zb - FRr) / ((w.zt - w.zb - 2 * FRr) / 6)))
        frac = ((zm_ - w.zb - FRr) / ((w.zt - w.zb - 2 * FRr) / 6)) - j
        return 'slat' if 0.25 < frac < 0.75 else 'back'
    nx, nz = len(xs) - 1, len(zs) - 1
    typ = np.empty((nx, nz), object)
    for a in range(nx):
        for b in range(nz): typ[a, b] = region(0.5 * (xs[a] + xs[a + 1]), 0.5 * (zs[b] + zs[b + 1]))
    def wallcol(t1, t2):
        if t1 in ('sill', 'lint') or t2 in ('sill', 'lint'): return STONE * 0.93
        if t1 is None or t2 is None: return colors.REVEAL
        return COL['frame'] * 0.80 if w.kind == 'win' else np.array([60., 54., 50.])
    for a in range(nx):
        for b in range(nz):
            t = typ[a, b]
            if t is None: continue
            h = LV[t]
            quad = P3(k, [xs[a], xs[a + 1], xs[a + 1], xs[a]], [zs[b], zs[b], zs[b + 1], zs[b + 1]], h)
            emit(np.array([(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])]), COL[t], NV[k])
            for (da, db, edge) in ((1, 0, 'R'), (-1, 0, 'L'), (0, 1, 'T'), (0, -1, 'B')):
                na_, nb_ = a + da, b + db
                tn = typ[na_, nb_] if (0 <= na_ < nx and 0 <= nb_ < nz) else None
                if tn is not None and (da < 0 or db < 0): continue
                h2 = LV[tn]
                if abs(h2 - h) < 1e-9: continue
                if edge == 'R': p0, p1 = (xs[a + 1], zs[b]), (xs[a + 1], zs[b + 1])
                elif edge == 'L': p0, p1 = (xs[a], zs[b]), (xs[a], zs[b + 1])
                elif edge == 'T': p0, p1 = (xs[a], zs[b + 1]), (xs[a + 1], zs[b + 1])
                else: p0, p1 = (xs[a], zs[b]), (xs[a + 1], zs[b])
                qd = np.array([P3(k, p0[0], p0[1], h), P3(k, p1[0], p1[1], h), P3(k, p1[0], p1[1], h2), P3(k, p0[0], p0[1], h2)])
                d = {'R': RV[k], 'L': -RV[k], 'T': EZ, 'B': -EZ}[edge]
                emit(np.array([(qd[0], qd[1], qd[2]), (qd[0], qd[2], qd[3])]), wallcol(t, tn), d if h > h2 else -d)

for k in range(4): build_face(k)
P = np.concatenate(SP); Cc = np.concatenate(SC)
np.savez(S2 + 'wall.npz', P=P, C=Cc)
print('wall tris', len(P), 'time', round(time.time() - t0, 1))
