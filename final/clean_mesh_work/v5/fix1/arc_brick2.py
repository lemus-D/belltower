"""fix1/arc_brick.py - re-skin the smeared arcade brick (spandrels, bay jambs, loggia walls) as the same running-bond brick the shaft uses.
Input  base_noclk.npz (closed manifold, colour-split vertices).  Output arc_brick.npz: V,C,F of the base with the old arcade brick faces REMOVED,
and arc_soup.npz: corner soup (P,C) of the new sliced brick + the cleaned vault/roundel colours.  Everything in tower-local coordinates.
 * flat axis-aligned brick faces (planes x/y = +-0.729, +-0.348, jambs): sliced on the shaft's brick grid, flat colour per brick, mortar strips
 * roundel rings (tan brick ring around each stone disc): same grid, tan palette
 * curved arch reveals: flat colour per (course, arc-cell), no joints
 * teal vault: uniform smooth tile colour (colour-only change, geometry untouched)"""
import sys, time
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np
from geom import *
t0 = time.time()
d = np.load('base_noclk.npz'); V = d['V'].astype(np.float64); C = d['C'].astype(np.float64); F = d['F'].astype(np.int64)
BL = 0.0268; NCOURSE = int(round(((ZT - HS) - ZL) / 0.0100)); H = ((ZT - HS) - ZL) / NCOURSE; G = 0.0006
PHASE = [0.0031, 0.0117, 0.0063, 0.0152]
MORTAR = np.array([178., 170., 160.]); ZB0 = ZL
BASE = np.array([132., 106., 102.])
Y = V[F]; cen = Y.mean(1); nrm = np.cross(Y[:, 1] - Y[:, 0], Y[:, 2] - Y[:, 0]); ar = np.linalg.norm(nrm, axis=1); nrm /= ar[:, None] + 1e-30
Cv = C[F]; Cm = Cv.mean(1)
warm = ((Cv[:, :, 0] - Cv[:, :, 2]) > 35) & (Cv[:, :, 0] > Cv[:, :, 1])
low = (cen[:, 2] < 0.795) & (cen[:, 2] > -0.1)
isbrick = warm.all(1) & low
isgold = isbrick & (Cm[:, 0] > 185) & (Cm[:, 0] - Cm[:, 2] > 60)
flat = np.abs(nrm).max(1) > 0.995
isteal = low & ((Cm[:, 1] > Cm[:, 0] + 15)) & (cen[:, 2] > 0.3)
print('brick', isbrick.sum(), 'gold', isgold.sum(), 'flat', (isbrick & flat).sum(), 'curved', (isbrick & ~flat).sum(), 'teal', isteal.sum())

def hashv(*a): return hash01(*a)
def lowfreq(t, z, k):
    def vn(sc, seed):
        a, b = t / sc, z / sc; ia, ib = np.floor(a).astype(np.int64), np.floor(b).astype(np.int64); fa, fb = a - ia, b - ib
        fa = fa * fa * (3 - 2 * fa); fb = fb * fb * (3 - 2 * fb)
        h = lambda i, j: hashv(i + 1000, j + 1000, seed * 7 + k)
        return (h(ia, ib) * (1 - fa) * (1 - fb) + h(ia + 1, ib) * fa * (1 - fb) + h(ia, ib + 1) * (1 - fa) * fb + h(ia + 1, ib + 1) * fa * fb) - 0.5
    v = 0.10 * vn(0.22, 1) + 0.08 * vn(0.55, 2)
    return np.stack([1 + v, 1 + 0.9 * v, 1 + 0.9 * v], 1)
def brick_colour(t, z, k, i, m, base=BASE, shade=1.0):
    u1, u2, u3, u4 = [hashv(k, i, m, q) for q in (1, 2, 3, 4)]
    c = base[None] * lowfreq(t, z, k) * (1 + 0.16 * (u1 - 0.5))[:, None] + np.stack([22 * (u2 - 0.5), 12 * (u3 - 0.5), 12 * (u3 - 0.5) + 6 * (u2 - 0.5)], 1)
    c = np.where((u4 < 0.10)[:, None], c * 0.80, c); c = np.where((u4 > 0.93)[:, None], c + np.array([22, 16, 6]), c)
    return np.clip(c * shade, 0, 255)

# ---------------------------------------------------------------- slicing with parent tracking
def slice_plane(V, F, par, nvec, dd, eps=1e-4):
    s = V @ nvec - dd
    sg = np.where(np.abs(s) < eps, 0, np.sign(s)).astype(np.int8)
    a, b, cc = F[:, 0], F[:, 1], F[:, 2]
    sa, sb, sc = sg[a], sg[b], sg[cc]
    cross = np.stack([sa * sb == -1, sb * sc == -1, sc * sa == -1], 1); ncr = cross.sum(1)
    if ncr.sum() == 0: return V, F, par
    e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    ce = e[cross]; ces = np.sort(ce, 1)
    key = ces[:, 0] * len(V) + ces[:, 1]; uk, ui, inv = np.unique(key, return_index=True, return_inverse=True)
    A = ces[ui, 0]; B = ces[ui, 1]; t = s[A] / (s[A] - s[B])
    newP = V[A] + t[:, None] * (V[B] - V[A]); newid = len(V) + np.arange(len(uk))
    emid = np.full((len(F), 3), -1, np.int64); emid[cross] = newid[inv.ravel()]
    V = np.vstack([V, newP])
    keep = ncr == 0; out = [F[keep]]; outp = [par[keep]]
    t2 = np.nonzero(ncr == 2)[0]
    if len(t2):
        Ft = F[t2]; Et = emid[t2]; cr = cross[t2]
        vi = np.where(cr[:, 0] & cr[:, 2], 0, np.where(cr[:, 0] & cr[:, 1], 1, 2)); ar_ = np.arange(len(t2))
        v = Ft[ar_, vi]; aa = Ft[ar_, (vi + 1) % 3]; bb = Ft[ar_, (vi + 2) % 3]
        p = Et[ar_, vi]; q = Et[ar_, (vi + 2) % 3]
        out += [np.stack([v, p, q], 1), np.stack([p, aa, bb], 1), np.stack([p, bb, q], 1)]; outp += [par[t2]] * 3
    t1 = np.nonzero(ncr == 1)[0]
    if len(t1):
        Ft = F[t1]; Et = emid[t1]; cr = cross[t1]
        ei = np.argmax(cr, 1); ar_ = np.arange(len(t1))
        aa = Ft[ar_, ei]; bb = Ft[ar_, (ei + 1) % 3]; c_ = Ft[ar_, (ei + 2) % 3]; m = Et[ar_, ei]
        out += [np.stack([aa, m, c_], 1), np.stack([m, bb, c_], 1)]; outp += [par[t1]] * 2
    return V, np.concatenate(out), np.concatenate(outp)


import triangle as tr, os
AMAX = 0.0040
def retriangulate(Fk, nvec, tag=''):
    """replace the dense coplanar triangulation of a planar patch by a coarse constrained Delaunay triangulation of its boundary (no new vertices)."""
    pk = np.rint(V[Fk.ravel()] / 1e-7).astype(np.int64); u, first, inv = np.unique(pk, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    Fp = inv.reshape(-1, 3); P3 = V[Fk.ravel()][first]
    e1 = np.cross(nvec, [0, 0, 1.0]); 
    if np.linalg.norm(e1) < 1e-6: e1 = np.array([1.0, 0, 0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(nvec, e1)       # e1 x e2 = n
    P2 = np.c_[P3 @ e1, P3 @ e2]
    he = np.concatenate([Fp[:, [0, 1]], Fp[:, [1, 2]], Fp[:, [2, 0]]])
    kk = he[:, 0] * len(u) + he[:, 1]; rk = he[:, 1] * len(u) + he[:, 0]
    cnt = np.isin(kk, rk)
    be = he[~cnt]
    if len(be) == 0: return None
    used = np.unique(be); rm = -np.ones(len(u), np.int64); rm[used] = np.arange(len(used))
    pts = P2[used]; seg = rm[be]
    from scipy.spatial import cKDTree
    A2 = pts[seg[:, 0]]; B2 = pts[seg[:, 1]]
    def winding(c):
        wn = np.zeros(len(c))
        for i0 in range(0, len(c), 3000):
            cc = c[i0:i0 + 3000]; cx = cc[:, None, 0]; cy = cc[:, None, 1]
            up = (A2[None, :, 1] <= cy) & (B2[None, :, 1] > cy); dn = (B2[None, :, 1] <= cy) & (A2[None, :, 1] > cy)
            cr = (B2[None, :, 0] - A2[None, :, 0]) * (cy - A2[None, :, 1]) - (cx - A2[None, :, 0]) * (B2[None, :, 1] - A2[None, :, 1])
            wn[i0:i0 + 3000] = ((up & (cr > 0)).sum(1) - (dn & (cr < 0)).sum(1))
        return wn
    lo = pts.min(0); hi = pts.max(0); SP_ = 0.02
    gx, gy = np.meshgrid(np.arange(lo[0] + SP_ / 2, hi[0], SP_), np.arange(lo[1] + SP_ / 2, hi[1], SP_)); lat = np.c_[gx.ravel(), gy.ravel()]
    if len(lat):
        dd, _ = cKDTree(pts).query(lat); lat = lat[dd > 0.007]
        if len(lat): lat = lat[winding(lat) > 0.5]
    pin = np.vstack([pts, lat]) if len(lat) else pts
    r = tr.triangulate(dict(vertices=pin, segments=seg), 'p')
    nex = len(r['vertices']) - len(pin)
    if nex: print('   steiner(unexpected)', nex, tag)
    nex = len(r['vertices']) - len(pts)
    T = r['triangles']; pts_all = r['vertices']; cen2 = pts_all[T].mean(1)
    wn = winding(cen2)
    T = T[wn > 0.5]
    # orientation: make CCW in (e1,e2) => normal n
    p0, p1, p2 = pts_all[T[:, 0]], pts_all[T[:, 1]], pts_all[T[:, 2]]
    ar2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    T = np.where((ar2 > 0)[:, None], T, T[:, [0, 2, 1]])
    offs = float(np.median(P3 @ nvec))
    P3u = P3[used]
    if nex:
        ex = pts_all[len(pts):]; P3u = np.vstack([P3u, ex[:, :1] * e1 + ex[:, 1:2] * e2 + offs * nvec])
    return P3u, T

TAN = np.array([190., 158., 112.])
Vcur = V.copy()
soupP = []; soupC = []
bidx = np.nonzero(isbrick & flat)[0]
ax = np.abs(nrm[bidx]).argmax(1); sg_ = np.sign(nrm[bidx][np.arange(len(bidx)), ax]).astype(int)
pl = np.round(cen[bidx][np.arange(len(bidx)), ax], 3)
kmap = {(1, 1): 0, (0, -1): 1, (1, -1): 2, (0, 1): 3}      # (axis, sign) -> shaft face index (normal +y,-x,-y,+x)

from scipy.cluster.hierarchy import fcluster, linkage
ROUND = {}
gidx = np.nonzero(isgold & flat)[0]
axg = np.abs(nrm[gidx]).argmax(1); sgg = np.sign(nrm[gidx][np.arange(len(gidx)), axg]).astype(int); plg = np.round(cen[gidx][np.arange(len(gidx)), axg], 3)
for key in set(zip(axg, sgg, plg)):
    sel = gidx[(axg == key[0]) & (sgg == key[1]) & (plg == key[2])]
    if len(sel) < 20: continue
    Pc_ = cen[sel]; hb = Pc_[:, 1 - key[0]]; zz = Pc_[:, 2]
    L = fcluster(linkage(np.c_[hb, zz], 'single'), 0.03, 'distance')
    for l in np.unique(L):
        m = L == l
        if m.sum() < 20: continue
        vv = V[np.unique(F[sel[m]].ravel())]; hv = vv[:, 1 - key[0]]; zv = vv[:, 2]
        cb, cz = (hv.min() + hv.max()) / 2, (zv.min() + zv.max()) / 2
        for _ in range(2):
            rad = np.hypot(hv - cb, zv - cz); ins = rad < np.percentile(rad, 12)
            A_ = np.c_[2 * hv[ins], 2 * zv[ins], np.ones(ins.sum())]; b_ = hv[ins] ** 2 + zv[ins] ** 2
            sol = np.linalg.lstsq(A_, b_, rcond=None)[0]; cb, cz = sol[0], sol[1]
        rin = float(np.sqrt(sol[2] + cb * cb + cz * cz))
        ROUND.setdefault(key, []).append((cb, cz, rin, rin + 0.017))
print('roundels', sum(len(v) for v in ROUND.values()), list(ROUND.items())[:2])
keys = {}
for q in range(len(bidx)): keys.setdefault((ax[q], sg_[q], pl[q]), []).append(bidx[q])
tt = time.time()
for (A, S, P), idx in sorted(keys.items()):
    if os.environ.get('ONLY') and str(P) not in os.environ['ONLY'].split(','): continue
    k = kmap[(A, S)]; idx = np.array(idx)
    nvec = np.zeros(3); nvec[A] = S
    res = retriangulate(F[idx], nvec, str((A, S, P)))
    if res is None: continue
    print('  retri', (A, S, P), len(idx), '->', len(res[1]))
    P3u, T = res
    base_n = len(Vcur); Vcur = np.vstack([Vcur, P3u]); Fk = T + base_n; par = np.zeros(len(Fk), np.int64)
    ng = len(idx)
    zs = Vcur[Fk.ravel(), 2]; zlo, zhi = zs.min() - 0.01, zs.max() + 0.01
    j0 = int(np.floor((zlo - ZB0) / H)); j1 = int(np.ceil((zhi - ZB0) / H))
    for j in range(j0, j1 + 1):
        for dz in (-G, G):
            z = ZB0 + H * j + dz
            if zlo < z < zhi: Vcur, Fk, par = slice_plane(Vcur, Fk, par, np.array([0, 0, 1.0]), z)
    # split by course parity (rows) and slice each set with its own joint planes only
    cz_ = Vcur[Fk].mean(1)[:, 2]; row = np.floor((cz_ - ZB0) / H).astype(np.int64)
    outF = []
    for par_ in (0, 1):
        sel_ = (row % 2) == par_
        Fq = Fk[sel_]; pq = np.zeros(len(Fq), np.int64)
        if len(Fq) == 0: continue
        tv = Vcur[Fq.ravel()] @ RV[k]; tl, tr_ = tv.min() - 0.02, tv.max() + 0.02
        m0 = int(np.floor((tl - PHASE[k]) / BL - 0.5 * par_)) - 1; m1 = int(np.ceil((tr_ - PHASE[k]) / BL - 0.5 * par_)) + 1
        for m in range(m0, m1 + 1):
            for dt in (-G, G):
                Vcur, Fq, pq = slice_plane(Vcur, Fq, pq, RV[k], (m + 0.5 * par_) * BL + PHASE[k] + dt)
        outF.append(Fq)
    Fk = np.concatenate(outF); par = np.zeros(len(Fk), np.int64)
    # colours per triangle
    Pc = Vcur[Fk].mean(1); tm = Pc @ RV[k]; zm = Pc[:, 2]
    zf = (zm - ZB0) / H; i_ = np.floor(zf).astype(np.int64); off = 0.5 * (i_ % 2)
    xj = (tm - PHASE[k]) / BL - off; mi = np.floor(xj).astype(np.int64)
    dzm = np.minimum(zf - i_, 1 - (zf - i_)) * H; dtm = np.minimum(xj - mi, 1 - (xj - mi)) * BL
    mort = (dzm < G + 1e-7) | (dtm < G + 1e-7)
    shade = 0.93 if abs(P) < 0.5 else 1.0
    cols = brick_colour(tm, zm, np.full(len(tm), k), i_, mi, shade=shade)
    gm = np.zeros(len(par), bool)
    Bc = Pc[:, 1 - A]                                    # in-plane horizontal coordinate (the horizontal axis other than the normal axis)
    for (cb, cz, rin, rout) in ROUND.get((A, S, P), []):
        rr = np.hypot(Bc - cb, Pc[:, 2] - cz); gm |= (rr > rin - 2e-4) & (rr < rout)
    if gm.any(): cols[gm] = brick_colour(tm[gm], zm[gm], np.full(gm.sum(), k), i_[gm], mi[gm], base=TAN * np.array([0.85, 0.80, 0.70]))
    cols[mort] = MORTAR
    soupP.append(Vcur[Fk]); soupC.append(np.repeat(cols[:, None, :], 3, 1))
    print('  group', (A, S, P), len(idx), '->', len(Fk), round(time.time() - tt, 1)); tt = time.time()

# ---------------------------------------------------------------- curved reveals: flat colour per (course, arc cell), no joints
cidx = np.nonzero(isbrick & ~flat)[0]
if len(cidx):
    n_ = nrm[cidx]; p_ = cen[cidx]
    # arch axis = horizontal axis along which the normal has no component
    axis = np.where(np.abs(n_[:, 0]) < np.abs(n_[:, 1]), 0, 1)              # normal mostly along y -> arch axis is y ... (reveal faces: normal in x-z plane => axis y)
    axis = np.where(np.abs(n_[:, 1]) < np.abs(n_[:, 0]), 1, 0)              # axis along the horizontal direction with the smaller normal component
    along = np.where(axis == 0, p_[:, 0], p_[:, 1])
    th = np.arctan2(n_[:, 2], np.where(axis == 1, n_[:, 0], n_[:, 1]))
    ci = np.floor(along / BL).astype(np.int64); cj = np.floor(th * 0.11 / (H * 1.0)).astype(np.int64)
    kk = np.full(len(cidx), 5)
    cols = brick_colour(p_[:, 0], p_[:, 2], kk, cj, ci, shade=0.88)
    soupP.append(Vcur[F[cidx]]) if False else soupP.append(V[F[cidx]]); soupC.append(np.repeat(cols[:, None, :], 3, 1))
# ---------------------------------------------------------------- teal vault: smooth uniform tile colour
Cn = C.copy()
tv = np.unique(F[isteal].ravel())
Pv = V[tv]
lf = 1 + 0.025 * (hashv(np.floor(Pv[:, 0] / 0.12).astype(np.int64), np.floor(Pv[:, 1] / 0.12).astype(np.int64), 91) - 0.5) * 0   # no noise: clean
Cn[tv] = np.array([104., 146., 138.])[None] * np.ones((len(tv), 1))
print('teal vertices recoloured', len(tv))
keep = ~(isbrick)
Fk_ = F[keep]
used = np.unique(Fk_); rm = -np.ones(len(V), np.int64); rm[used] = np.arange(len(used))
np.savez('arc_brick2.npz', V=V[used], C=Cn[used].astype(np.uint8), F=rm[Fk_])
np.savez('arc_soup2.npz', P=np.concatenate(soupP), C=np.concatenate(soupC))
print('base faces kept', len(Fk_), 'soup tris', sum(len(p) for p in soupP), round(time.time() - t0, 1))
