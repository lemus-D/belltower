"""Refinement (conformal long-edge splitting) + procedural per-triangle colouring of the CSG arcade model."""
import numpy as np

ID_WALL, ID_LIME, ID_DOOR, ID_BRONZE, ID_GLASS, ID_ROOF, ID_SHAFT = 0, 1, 2, 3, 4, 5, 6
ID_CAVL, ID_CAVU, ID_ARCL, ID_ARCU, ID_DOORREC, ID_WINREC = 10, 11, 12, 13, 14, 15
FACE_ANG = [0, -90, 180, 90]
ZF = -0.0575
# material classes
(M_BRICK, M_BRICKIN, M_LIME, M_VAULT, M_FLOOR, M_DOOR, M_BRONZE, M_GLASS, M_ROOF, M_SHAFT, M_BASE, M_STEPS, M_FRAME, M_LOUV) = range(14)
LIM = {M_BRICK: 0.012, M_BRICKIN: 0.02, M_LIME: 0.06, M_VAULT: 0.02, M_FLOOR: 0.025, M_DOOR: 0.012, M_BRONZE: 0.03,
       M_GLASS: 0.03, M_ROOF: 0.06, M_SHAFT: 0.012, M_BASE: 0.2, M_STEPS: 9.0, M_FRAME: 0.06, M_LOUV: 0.05}


def hash01(*a):
    h = np.zeros(np.broadcast(*a).shape, np.uint64) + np.uint64(1469598103934665603)
    for x in a:
        h = (h ^ np.asarray(x).astype(np.int64).astype(np.uint64)) * np.uint64(1099511628211)
        h ^= h >> np.uint64(29)
    return (h % np.uint64(1000003)).astype(np.float64) / 1000003.0


def tri_geom(V, F):
    P0, P1, P2 = V[F[:, 0]].astype(np.float64), V[F[:, 1]].astype(np.float64), V[F[:, 2]].astype(np.float64)
    n = np.cross(P1 - P0, P2 - P0); a = np.linalg.norm(n, axis=1) + 1e-30
    return (P0 + P1 + P2) / 3, n / a[:, None], a / 2


def classify(V, F, fid, Cpart):
    """-> material class array (len F) and, for steps faces, colour."""
    c, n, _ = tri_geom(V, F)
    nz = n[:, 2]
    cls = np.full(len(F), M_LIME, np.int32)
    out_ax = np.where(np.abs(c[:, 0]) > np.abs(c[:, 1]), 0, 1)
    out_dir = np.stack([np.sign(c[:, 0]) * (out_ax == 0), np.sign(c[:, 1]) * (out_ax == 1), np.zeros(len(F))], 1)
    radial = (n * out_dir).sum(1)                       # >0.9 -> facing away from tower axis along its nearest face
    f = fid
    m = f == ID_LIME; cls[m] = M_LIME
    m = f == ID_WALL
    cls[m] = M_BRICK
    cls[m & (nz < -0.9) & (c[:, 2] < -0.1)] = M_BASE
    cls[m & (nz > 0.9)] = M_LIME
    m = f == ID_CAVL
    cls[m] = M_BRICKIN; cls[m & (nz > 0.9)] = M_FLOOR
    m = f == ID_CAVU
    cls[m] = M_VAULT; cls[m & ((np.abs(n[:, 0]) > 0.9) | (np.abs(n[:, 1]) > 0.9))] = M_BRICKIN
    m = f == ID_ARCL
    cls[m] = M_BRICKIN; cls[m & (nz > 0.9)] = M_FLOOR
    m = f == ID_ARCU
    cls[m] = M_VAULT
    cheb = np.maximum(np.abs(c[:, 0]), np.abs(c[:, 1]))
    cls[((f == ID_ARCL) | (f == ID_ARCU)) & (cheb > 0.6985)] = M_LIME
    m = f == ID_DOORREC
    cls[m] = M_FRAME; cls[m & (radial > 0.9)] = M_DOOR; cls[m & (nz > 0.9)] = M_FLOOR
    m = f == ID_WINREC
    cls[m] = M_FRAME; cls[m & (radial > 0.9)] = M_GLASS
    m = f == 16
    cls[m] = M_FRAME; cls[m & (radial > 0.9)] = M_LOUV
    cls[f == ID_BRONZE] = M_BRONZE
    m = f == ID_ROOF; cls[m] = M_LIME; cls[m & (nz > 0.9)] = M_ROOF
    cls[f == ID_SHAFT] = M_SHAFT
    cls[f >= 1000] = M_STEPS
    return cls


def refine(V, F, fid, cls, passes=30):
    """conformal longest-edge-bisection refinement: every edge longer than the limit of its incident triangles is split."""
    V = V.astype(np.float64)
    limtab = np.array([LIM[k] for k in range(14)])
    for it in range(passes):
        n = len(F)
        lim = limtab[cls]
        e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
        es = np.sort(e, axis=2).reshape(-1, 2)
        key = es[:, 0].astype(np.int64) * (len(V) + 1) + es[:, 1]
        uk, inv = np.unique(key, return_inverse=True)
        inv = inv.ravel()
        elim = np.full(len(uk), 1e9); np.minimum.at(elim, inv, np.repeat(lim, 3))
        elen = np.zeros(len(uk)); elen[inv] = np.linalg.norm(V[es[:, 0]] - V[es[:, 1]], axis=1)
        mark = elen > elim
        if not mark.any():
            break
        ue = inv.reshape(n, 3); L = elen[ue]; li = np.argmax(L, 1); ar = np.arange(n)
        while True:
            anym = mark[ue].any(1); need = anym & ~mark[ue[ar, li]]
            if not need.any(): break
            mark[ue[ar[need], li[need]]] = True
        ea = np.zeros(len(uk), np.int64); eb = np.zeros(len(uk), np.int64); ea[inv] = es[:, 0]; eb[inv] = es[:, 1]
        sid = np.nonzero(mark)[0]
        mid = (V[ea[sid]] + V[eb[sid]]) / 2
        newidx = np.full(len(uk), -1, np.int64); newidx[sid] = len(V) + np.arange(len(sid))
        V = np.vstack([V, mid])
        mk = newidx[ue]
        bits = (mk[:, 0] >= 0) * 1 + (mk[:, 1] >= 0) * 2 + (mk[:, 2] >= 0) * 4
        v0, v1, v2 = F[:, 0], F[:, 1], F[:, 2]; m0, m1, m2 = mk[:, 0], mk[:, 1], mk[:, 2]
        outF = [F[bits == 0]]; outf = [fid[bits == 0]]; outc = [cls[bits == 0]]

        def add(sel, tris):
            if not sel.any(): return
            for t in tris:
                outF.append(np.stack([t[0][sel], t[1][sel], t[2][sel]], 1)); outf.append(fid[sel]); outc.append(cls[sel])

        def dist(a, b):
            return np.linalg.norm(V[a] - V[b], axis=1)
        s = bits == 1; add(s, [(v0, m0, v2), (m0, v1, v2)])
        s = bits == 2; add(s, [(v1, m1, v0), (m1, v2, v0)])
        s = bits == 4; add(s, [(v2, m2, v1), (m2, v0, v1)])
        # two marked edges: quad split along the shorter diagonal
        for bb, corner, qa, qb in ((3, lambda: (m0, v1, m1), None, None), (5, lambda: (v0, m0, m2), None, None), (6, lambda: (v2, m2, m1), None, None)):
            s = bits == bb
            if not s.any(): continue
            add(s, [corner()])
            if bb == 3:
                d1 = dist(v0, m1); d2 = dist(m0, v2)
                t1 = [(v0, m0, m1), (v0, m1, v2)]; t2 = [(v0, m0, v2), (m0, m1, v2)]
            elif bb == 5:
                d1 = dist(m0, v2); d2 = dist(v1, m2)
                t1 = [(m0, v1, v2), (m0, v2, m2)]; t2 = [(m0, v1, m2), (v1, v2, m2)]
            else:
                d1 = dist(v0, m1); d2 = dist(v1, m2)
                t1 = [(v0, v1, m1), (v0, m1, m2)]; t2 = [(v0, v1, m2), (v1, m1, m2)]
            c1 = s & (d1 <= d2); c2 = s & (d1 > d2)
            add(c1, t1); add(c2, t2)
        s = bits == 7; add(s, [(v0, m0, m2), (m0, v1, m1), (m2, m1, v2), (m0, m1, m2)])
        F = np.concatenate(outF).astype(np.int64); fid = np.concatenate(outf); cls = np.concatenate(outc)
    return V, F, fid, cls


def face_frame(c):
    """for centroids: which face (0:+y,1:+x,2:-y,3:-x), local (t, d) with d = distance along outward axis"""
    ax = np.abs(c[:, 0]) > np.abs(c[:, 1])
    k = np.where(ax, np.where(c[:, 0] > 0, 1, 3), np.where(c[:, 1] > 0, 0, 2))
    ang = np.radians(np.array(FACE_ANG, float))[k]
    ca, sa = np.cos(-ang), np.sin(-ang)
    t = ca * c[:, 0] - sa * c[:, 1]; d = sa * c[:, 0] + ca * c[:, 1]
    return k, t, d


def brick_tone(u, z, seed, h=0.0125, ln=0.034, amp=1.0):
    r = np.floor(z / h + 1e-9); col = np.floor(u / ln + 0.5 * (r % 2) + 1e-9)
    x = hash01(r, col, seed)
    x2 = hash01(r * 7 + 3, col * 13 + 5, seed + 11)
    tone = 1.0 + (x - 0.5) * 0.20 * amp
    tone = np.where(x2 < 0.10, tone * (1 - 0.18 * amp), tone)
    tone = np.where(x2 > 0.92, tone * (1 + 0.10 * amp), tone)
    return tone


def colorize(V, F, fid, cls, Cpart, Fpart):
    c, n, _ = tri_geom(V, F)
    nz = n[:, 2]
    col = np.zeros((len(F), 3))
    LIME = np.array([190., 182., 171.]); BRICK = np.array([156., 110., 100.]); SHAFT = np.array([139., 113., 108.])
    FLOOR = np.array([198., 194., 186.]); VAULT = np.array([98., 144., 136.]); DOOR = np.array([74., 58., 46.])
    BRONZE = np.array([84., 64., 40.]); GLASS = np.array([52., 66., 82.]); ROOF = np.array([148., 146., 141.]); BASE = np.array([112., 110., 106.])
    k, t, d = face_frame(c)
    # lime
    m = cls == M_LIME
    col[m] = LIME
    col[m & (nz < -0.5)] = LIME * 0.9
    col[m & (nz > 0.7)] = LIME * 1.03
    col[cls == M_FRAME] = LIME * 0.9
    # brick (outer wall, decals) -- use face frame (t, z)
    m = cls == M_BRICK
    tone = brick_tone(t, c[:, 2], k, amp=0.8)
    col[m] = BRICK * tone[m, None]
    # roundel rings
    dd = np.full(len(F), 9.0)
    for tc in (0.18, -0.18, 0.363, -0.363, 0.609, -0.609):
        dd = np.minimum(dd, np.hypot(t - tc, c[:, 2] - 0.535))
    ring = m & (dd > 0.026) & (dd < 0.044) & (d > 0.7)
    tone2 = 0.92 + 0.16 * hash01(np.floor(np.arctan2(c[:, 2] - 0.535, t) * 20), k, 77)
    col[ring] = (np.array([196., 160., 116.]) * tone2[:, None])[ring]
    # interior brick: u along the wall
    m = cls == M_BRICKIN
    u = np.where(np.abs(n[:, 1]) > np.abs(n[:, 0]), c[:, 0], c[:, 1])
    tone = brick_tone(u, c[:, 2], 5, amp=0.7)
    col[m] = BRICK * tone[m, None] * 0.86
    # shaft stub
    m = cls == M_SHAFT
    u = np.where(np.abs(n[:, 1]) > np.abs(n[:, 0]), c[:, 0], c[:, 1])
    tone = brick_tone(u, c[:, 2], 9, amp=0.4)
    zb = np.clip((c[:, 2] - 1.0) / 0.14, 0, 1); zb = zb * zb * (3 - 2 * zb)
    SH = (np.array([126., 96., 90.])[None, :] * (1 - zb[:, None]) + SHAFT[None, :] * zb[:, None])
    col[m] = (SH * tone[:, None])[m]
    # vault tiles (3D cell hash)
    m = cls == M_VAULT
    cell = np.floor(c / 0.024)
    tn = 0.92 + 0.14 * hash01(cell[:, 0], cell[:, 1], cell[:, 2])
    col[m] = VAULT * tn[m, None] * 0.93
    # floor slabs
    m = cls == M_FLOOR
    sx = np.floor((c[:, 0] + 0.11) / 0.22); sy = np.floor((c[:, 1] + 0.11) / 0.22)
    tn = 0.965 + 0.05 * hash01(sx, sy, 3)
    col[m] = FLOOR * tn[m, None] * 0.97
    # door with two recessed panels
    m = cls == M_DOOR
    col[m] = DOOR
    pan = m & (np.abs(t) < 0.047) & (((c[:, 2] > 0.145) & (c[:, 2] < 0.24)) | ((c[:, 2] > -0.03) & (c[:, 2] < 0.125)))
    col[pan] = DOOR * 0.78
    col[cls == M_BRONZE] = BRONZE
    col[cls == M_GLASS] = GLASS
    col[cls == M_LOUV] = np.array([196., 194., 186.])
    col[cls == M_ROOF] = ROOF
    col[cls == M_BASE] = BASE
    # steps part colours
    m = cls == M_STEPS
    col[m] = Cpart[Fpart[fid[m] - 1000, 0]]
    return np.clip(col, 0, 255).astype(np.uint8)
