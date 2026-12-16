"""Step 3, stage B: material classification, brick-panel slicing (running bond, same grid/palette as the shaft wall), conformal refinement of the
stone, procedural colours.  Input belfry_raw.npz.  Output belfry_col.npz: P (n,3,3) float64 triangle corners, C (n,3,3) float colours (corner soup;
vertices are welded by (position, colour) in assemble3.py)."""
import sys, time
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s3'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2')
import numpy as np
from geom import *
import colors
t0 = time.time()
d = np.load('belfry_raw.npz'); V = d['V'].astype(np.float64); F = d['F'].astype(np.int64); fid = d['fid'].astype(np.int64)
ID_BRICK, ID_STONE, ID_POCK, ID_BACK, ID_DRUM = 0, 1, 2, 3, 4
# geometry constants shared with belfry.py
pr = np.load(S2 + 'prep.npz')
hx1, hy1 = pr['us_P0'][0][0], pr['us_P0'][0][1]; hx0 = pr['us_P0'][-1][0]; hy0 = pr['us_P2'][0][1]
PLANE = {0: ('y', hy1, 1), 1: ('x', hx0, -1), 2: ('y', hy0, -1), 3: ('x', hx1, 1)}
BRK = -0.010
# brick grid exactly as in s2/wall.py
BL = 0.0268; ZB0 = ZL; ZB1 = ZT - HS
NCOURSE = int(round((ZB1 - ZB0) / 0.0100)); H = (ZB1 - ZB0) / NCOURSE; G = 0.0006
PHASE = [0.0031, 0.0117, 0.0063, 0.0152]
MORTAR = np.array([178., 170., 160.])
STONE_T = np.array([193., 184., 170.])
ROOFC = np.array([146., 140., 131.]); DARK = np.array([54., 47., 44.]); BACKC = np.array([96., 88., 80.]); BRICKD = np.array([158., 92., 78.])
(M_STONE, M_BRICKPANEL, M_BRICKSHADE, M_POCK, M_BACK, M_DRUM, M_ROOF) = range(7)
LIM = np.array([0.028, 1e9, 0.05, 0.05, 0.05, 0.02, 0.05])


def tri_geom(V, F):
    P0, P1, P2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(P1 - P0, P2 - P0); a = np.linalg.norm(n, axis=1) + 1e-30
    return (P0 + P1 + P2) / 3, n / a[:, None], a / 2


# ------------------------------------------------------------------ classify
c, n, area = tri_geom(V, F)
cls = np.full(len(F), M_STONE, np.int64)
face_of = np.full(len(F), -1, np.int64)
for k in range(4):
    ax, pl, sg = PLANE[k]; ia = 0 if ax == 'x' else 1
    isb = (fid == ID_BRICK) & (n[:, ia] * sg > 0.999) & (np.abs(c[:, ia] - (pl + sg * BRK)) < 2e-4)
    cls[isb] = M_BRICKPANEL; face_of[isb] = k
cls[(fid == ID_BRICK) & (cls != M_BRICKPANEL)] = M_BRICKSHADE
cls[fid == ID_POCK] = M_POCK; cls[fid == ID_BACK] = M_BACK; cls[fid == ID_DRUM] = M_DRUM
# roof deck: horizontal stone faces at the deck level inside the balustrade setback
ZD = 4.44
deck = (fid == ID_STONE) & (n[:, 2] > 0.99) & (np.abs(c[:, 2] - ZD) < 1e-6)
inner = (np.abs(c[:, 0] - 0.5 * (hx0 + hx1)) < 0.5 * (hx1 - hx0) - 0.031) & (np.abs(c[:, 1] - 0.5 * (hy0 + hy1)) < 0.5 * (hy1 - hy0) - 0.031)
cls[deck & inner] = M_ROOF
print('classes', np.bincount(cls, minlength=7), time.time() - t0)


# ------------------------------------------------------------------ refinement (conformal longest-edge bisection)
def refine(V, F, cls, lim_tab, passes=40):
    for it in range(passes):
        nF = len(F); lim = lim_tab[cls]
        e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
        es = np.sort(e, axis=2).reshape(-1, 2)
        key = es[:, 0].astype(np.int64) * (len(V) + 1) + es[:, 1]
        uk, inv = np.unique(key, return_inverse=True); inv = inv.ravel()
        elim = np.full(len(uk), 1e9); np.minimum.at(elim, inv, np.repeat(lim, 3))
        elen = np.zeros(len(uk)); elen[inv] = np.linalg.norm(V[es[:, 0]] - V[es[:, 1]], axis=1)
        mark = elen > elim
        if not mark.any(): break
        ue = inv.reshape(nF, 3); L = elen[ue]; li = np.argmax(L, 1); ar = np.arange(nF)
        while True:
            anym = mark[ue].any(1); need = anym & ~mark[ue[ar, li]]
            if not need.any(): break
            mark[ue[ar[need], li[need]]] = True
        ea = np.zeros(len(uk), np.int64); eb = np.zeros(len(uk), np.int64); ea[inv] = es[:, 0]; eb[inv] = es[:, 1]
        sid = np.nonzero(mark)[0]
        mid = (V[ea[sid]] + V[eb[sid]]) / 2
        newidx = np.full(len(uk), -1, np.int64); newidx[sid] = len(V) + np.arange(len(sid))
        V = np.vstack([V, mid]); mk = newidx[ue]
        bits = (mk[:, 0] >= 0) * 1 + (mk[:, 1] >= 0) * 2 + (mk[:, 2] >= 0) * 4
        v0, v1, v2 = F[:, 0], F[:, 1], F[:, 2]; m0, m1, m2 = mk[:, 0], mk[:, 1], mk[:, 2]
        outF = [F[bits == 0]]; outc = [cls[bits == 0]]

        def add(sel, tris):
            if not sel.any(): return
            for t in tris:
                outF.append(np.stack([t[0][sel], t[1][sel], t[2][sel]], 1)); outc.append(cls[sel])
        dist = lambda a, b: np.linalg.norm(V[a] - V[b], axis=1)
        s = bits == 1; add(s, [(v0, m0, v2), (m0, v1, v2)])
        s = bits == 2; add(s, [(v1, m1, v0), (m1, v2, v0)])
        s = bits == 4; add(s, [(v2, m2, v1), (m2, v0, v1)])
        for bb in (3, 5, 6):
            s = bits == bb
            if not s.any(): continue
            if bb == 3:
                add(s, [(m0, v1, m1)]); d1 = dist(v0, m1); d2 = dist(m0, v2)
                t1 = [(v0, m0, m1), (v0, m1, v2)]; t2 = [(v0, m0, v2), (m0, m1, v2)]
            elif bb == 5:
                add(s, [(v0, m0, m2)]); d1 = dist(m0, v2); d2 = dist(v1, m2)
                t1 = [(m0, v1, v2), (m0, v2, m2)]; t2 = [(m0, v1, m2), (v1, v2, m2)]
            else:
                add(s, [(v2, m2, m1)]); d1 = dist(v0, m1); d2 = dist(v1, m2)
                t1 = [(v0, v1, m1), (v0, m1, m2)]; t2 = [(v0, v1, m2), (v1, m1, m2)]
            add(s & (d1 <= d2), t1); add(s & (d1 > d2), t2)
        s = bits == 7; add(s, [(v0, m0, m2), (m0, v1, m1), (m2, m1, v2), (m0, m1, m2)])
        F = np.concatenate(outF).astype(np.int64); cls = np.concatenate(outc)
    return V, F, cls


face_of_t = face_of          # carried through refinement only for brick panels (never split by refine because limit is huge, but neighbours may split their edges)
V2, F2, cls2 = refine(V, F, cls, LIM)
print('refined', len(F2), time.time() - t0)

# ------------------------------------------------------------------ brick panel slicing
def slice_plane(V, F, nvec, dd, eps=1e-4):
    s = V @ nvec - dd
    sg = np.where(np.abs(s) < eps, 0, np.sign(s)).astype(np.int8)
    a, b, cc = F[:, 0], F[:, 1], F[:, 2]
    sa, sb, sc = sg[a], sg[b], sg[cc]
    cross = np.stack([sa * sb == -1, sb * sc == -1, sc * sa == -1], 1)
    ncr = cross.sum(1)
    if ncr.sum() == 0: return V, F
    # unique crossing edges -> new vertices
    e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    ce = e[cross]; ces = np.sort(ce, 1)
    key = ces[:, 0] * len(V) + ces[:, 1]; uk, ui, inv = np.unique(key, return_index=True, return_inverse=True)
    A = ces[ui, 0]; B = ces[ui, 1]; t = s[A] / (s[A] - s[B])
    newP = V[A] + t[:, None] * (V[B] - V[A]); newid = len(V) + np.arange(len(uk))
    emid = np.full((len(F), 3), -1, np.int64); emid[cross] = newid[inv.ravel()]
    V = np.vstack([V, newP])
    keep = ncr == 0; out = [F[keep]]
    # two crossings: odd vertex v
    t2 = np.nonzero(ncr == 2)[0]
    if len(t2):
        Ft = F[t2]; Et = emid[t2]; cr = cross[t2]
        # edges: 0:(v0,v1) 1:(v1,v2) 2:(v2,v0).  odd vertex = common vertex of the two crossing edges
        vi = np.where(cr[:, 0] & cr[:, 2], 0, np.where(cr[:, 0] & cr[:, 1], 1, 2))
        ar = np.arange(len(t2))
        v = Ft[ar, vi]; aa = Ft[ar, (vi + 1) % 3]; bb = Ft[ar, (vi + 2) % 3]
        p = Et[ar, vi]; q = Et[ar, (vi + 2) % 3]           # p on (v,aa), q on (bb,v)
        out += [np.stack([v, p, q], 1), np.stack([p, aa, bb], 1), np.stack([p, bb, q], 1)]
    t1 = np.nonzero(ncr == 1)[0]
    if len(t1):
        Ft = F[t1]; Et = emid[t1]; cr = cross[t1]
        ei = np.argmax(cr, 1); ar = np.arange(len(t1))          # crossing edge (a,b) = (ei, ei+1); the other vertex is on the plane
        aa = Ft[ar, ei]; bb = Ft[ar, (ei + 1) % 3]; c_ = Ft[ar, (ei + 2) % 3]; m = Et[ar, ei]
        out += [np.stack([aa, m, c_], 1), np.stack([m, bb, c_], 1)]
    return V, np.concatenate(out)


tb = time.time()
bm = cls2 == M_BRICKPANEL
Fb_all = F2[bm]; Fo = F2[~bm]; clo = cls2[~bm]
cb, nb_, _ = tri_geom(V2, Fb_all)
ZLO, ZHI = cb[:, 2].min() - 0.01, cb[:, 2].max() + 0.01
Vcur = V2; brick_tris = []; brick_face = []
for k in range(4):
    ax, pl, sg = PLANE[k]; ia = 0 if ax == 'x' else 1
    sel = (nb_[:, ia] * sg > 0.999)
    Fk = Fb_all[sel]
    # z planes
    j0 = int(np.floor((ZLO - ZB0) / H)); j1 = int(np.ceil((ZHI - ZB0) / H))
    for j in range(j0, j1 + 1):
        for dz in (-G, G):
            z = ZB0 + H * j + dz
            if z < ZLO or z > ZHI: continue
            Vcur, Fk = slice_plane(Vcur, Fk, np.array([0, 0, 1.0]), z)
    # joint planes in t = p @ RV[k]
    tvals = Vcur[Fk.ravel()] @ RV[k]
    tl, tr = tvals.min() - 0.02, tvals.max() + 0.02
    m0_ = int(np.floor((tl - PHASE[k]) / (BL / 2))) - 1; m1_ = int(np.ceil((tr - PHASE[k]) / (BL / 2))) + 1
    for m in range(m0_, m1_ + 1):
        for dt in (-G, G):
            tt = m * (BL / 2) + PHASE[k] + dt
            Vcur, Fk = slice_plane(Vcur, Fk, RV[k], tt)
    brick_tris.append(Fk); brick_face.append(np.full(len(Fk), k))
Fb = np.concatenate(brick_tris); bface = np.concatenate(brick_face)
print('bricks sliced', len(Fb_all), '->', len(Fb), time.time() - tb)
V3 = Vcur
# ------------------------------------------------------------------ colours
def vnoise(P, sc, seed):
    a = P / sc; i = np.floor(a).astype(np.int64); f = a - i; f = f * f * (3 - 2 * f); out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * hash01(i[:, 0] + dx + 500, i[:, 1] + dy + 500, i[:, 2] + dz + 500, seed)
    return out - 0.5


def stone_tone(P):
    return 1 + 0.07 * vnoise(P, 0.11, 1) + 0.05 * vnoise(P, 0.31, 2)


# non-brick triangles: per-vertex colours (corner soup)
c_o, n_o, _ = tri_geom(V3, Fo)
Pt_o = V3[Fo]; Cc_o = np.zeros((len(Fo), 3, 3))
for ci in range(3):
    P = Pt_o[:, ci]; nz = n_o[:, 2]
    base = np.zeros((len(Fo), 3))
    tone = stone_tone(P)[:, None]
    for cl in (M_STONE, M_BRICKSHADE, M_ROOF):
        m = clo == cl
        col = {M_STONE: STONE_T, M_BRICKSHADE: STONE_T, M_ROOF: ROOFC}[cl]
        base[m] = col * tone[m]
    m = np.isin(clo, (M_STONE, M_BRICKSHADE)) & (nz < -0.7); base[m] *= 0.90
    m = np.isin(clo, (M_STONE, M_BRICKSHADE)) & (nz > 0.7); base[m] *= 1.03
    m = (clo == M_BRICKSHADE); base[m] *= 0.93
    m = clo == M_POCK; base[m] = DARK * (1 + 0.1 * vnoise(P[m], 0.05, 4)[:, None]); base[m & (nz > 0.7)] *= 1.25
    m = clo == M_BACK; base[m] = BACKC * tone[m]
    m = clo == M_DRUM
    if m.any():
        Pm = P[m]; ang = np.arctan2(Pm[:, 1], Pm[:, 0]); r_ = np.floor((Pm[:, 2] - ZB0) / H + 1e-6); nbk = int(round(2 * np.pi * 0.222 / 0.0268))
        kk = np.floor(ang / (2 * np.pi) * nbk + 0.5 * (r_ % 2)).astype(np.int64)
        u = hash01(r_, kk, 77)
        base[m] = BRICKD[None] * (1 + 0.16 * (u - 0.5))[:, None]
    Cc_o[:, ci] = base
# brick triangles: flat colour per triangle from the shaft palette
c_b, n_b, _ = tri_geom(V3, Fb)
Cc_b = np.zeros((len(Fb), 3, 3))
for k in range(4):
    sel = np.nonzero(bface == k)[0]
    tm = c_b[sel] @ RV[k]; zm = c_b[sel, 2]
    zf = (zm - ZB0) / H; i_ = np.floor(zf).astype(np.int64)
    off = 0.5 * (i_ % 2)
    xj = (tm - PHASE[k]) / BL - off; mi = np.floor(xj).astype(np.int64)
    dzm = np.minimum(zf - i_, 1 - (zf - i_)) * H
    dtm = np.minimum(xj - mi, 1 - (xj - mi)) * BL
    mort = (dzm < G + 1e-7) | (dtm < G + 1e-7)
    base = colors.face_base(k)
    cols = np.array([base(tm[q], zm[q], k, i_[q], mi[q]) for q in range(len(sel))]) if len(sel) else np.zeros((0, 3))
    cols[mort] = MORTAR
    Cc_b[sel] = cols[:, None, :]
P = np.concatenate([V3[Fo], V3[Fb]]); Ccol = np.concatenate([Cc_o, Cc_b])
np.savez('belfry_col.npz', P=P, C=Ccol, nbrick=len(Fb))
print('saved', len(P), 'tris', time.time() - t0)
