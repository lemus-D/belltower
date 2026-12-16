"""fix1/arc_brick3.py - re-skin the smeared arcade brick (spandrels, bay jambs, loggia walls) as the same running-bond brick the shaft uses.
Input  base_noclk.npz (closed manifold, colour-split vertices).
Output arc_brick3.npz  : V,C,F of the base with the old arcade brick faces REMOVED (+ teal vault recoloured to one clean tile colour)
       arc_soup3.npz   : corner soup (P,C) of the new brick tiling + curved arch reveals
 * every flat axis-aligned brick patch (planes x/y = +-0.729, +-0.348, bay jambs ...) is rebuilt as an exact grid tiling on the shaft's brick grid
   (brick / head joint / bed joint rectangles, clipped to the patch outline with shapely, conformal at the lattice, flat colour per brick)
 * roundel rings: tan brick ring around each stone disc (clean annulus), same grid
 * curved arch reveals: flat colour per (course, arc-cell), no joints.  Teal vault: one smooth tile colour (geometry untouched)."""
import sys, time, os
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np, shapely
from shapely.geometry import Polygon
from geom import *
from scipy.cluster.hierarchy import fcluster, linkage
t0 = time.time()
d = np.load('base_noclk.npz'); V = d['V'].astype(np.float64); C = d['C'].astype(np.float64); F = d['F'].astype(np.int64)
BL = 0.0268; NCOURSE = int(round(((ZT - HS) - ZL) / 0.0100)); H = ((ZT - HS) - ZL) / NCOURSE; G = 0.0006
PHASE = [0.0031, 0.0117, 0.0063, 0.0152]
MORTAR = np.array([178., 170., 160.]); ZB0 = ZL
BASE = np.array([132., 106., 102.]); TAN = np.array([190., 158., 112.]) * np.array([0.85, 0.80, 0.70])
def tan_colour(i, m, k):
    u = hash01(k, i, m, 11); return np.clip(TAN[None] * (1 + 0.10 * (u - 0.5))[:, None], 0, 255)
Y = V[F]; cen = Y.mean(1); nrm = np.cross(Y[:, 1] - Y[:, 0], Y[:, 2] - Y[:, 0]); ar = np.linalg.norm(nrm, axis=1); nrm /= ar[:, None] + 1e-30
Cv = C[F]; Cm = Cv.mean(1)
warm = ((Cv[:, :, 0] - Cv[:, :, 2]) > 35) & (Cv[:, :, 0] > Cv[:, :, 1])
low = (cen[:, 2] < 0.795) & (cen[:, 2] > -0.1)
isbrick = warm.all(1) & low
isgold = isbrick & (Cm[:, 0] > 185) & (Cm[:, 0] - Cm[:, 2] > 60)
flat = np.abs(nrm).max(1) > 0.99999
isteal = low & ((Cm[:, 1] > Cm[:, 0] + 15)) & (cen[:, 2] > 0.3)
print('brick', isbrick.sum(), 'gold', isgold.sum(), 'flat', (isbrick & flat).sum(), 'curved', (isbrick & ~flat).sum(), 'teal', isteal.sum())

def lowfreq(t, z, k):
    def vn(sc, seed):
        a, b = t / sc, z / sc; ia, ib = np.floor(a).astype(np.int64), np.floor(b).astype(np.int64); fa, fb = a - ia, b - ib
        fa = fa * fa * (3 - 2 * fa); fb = fb * fb * (3 - 2 * fb)
        h = lambda i, j: hash01(i + 1000, j + 1000, seed * 7 + k)
        return (h(ia, ib) * (1 - fa) * (1 - fb) + h(ia + 1, ib) * fa * (1 - fb) + h(ia, ib + 1) * (1 - fa) * fb + h(ia + 1, ib + 1) * fa * fb) - 0.5
    v = 0.10 * vn(0.22, 1) + 0.08 * vn(0.55, 2)
    return np.stack([1 + v, 1 + 0.9 * v, 1 + 0.9 * v], 1)
def brick_colour(t, z, k, i, m, base=BASE, shade=1.0):
    t = np.atleast_1d(t); k = np.broadcast_to(k, t.shape)
    u1, u2, u3, u4 = [hash01(k, i, m, q) for q in (1, 2, 3, 4)]
    c = base[None] * lowfreq(t, z, k) * (1 + 0.16 * (u1 - 0.5))[:, None] + np.stack([22 * (u2 - 0.5), 12 * (u3 - 0.5), 12 * (u3 - 0.5) + 6 * (u2 - 0.5)], 1)
    c = np.where((u4 < 0.10)[:, None], c * 0.80, c); c = np.where((u4 > 0.93)[:, None], c + np.array([22, 16, 6]), c)
    return np.clip(c * shade, 0, 255)

# ---------------------------------------------------------------- roundel rings (clean annulus around each stone disc)
ROUND = {}; C3 = []
gidx = np.nonzero(isgold & flat)[0]
axg = np.abs(nrm[gidx]).argmax(1); sgg = np.sign(nrm[gidx][np.arange(len(gidx)), axg]).astype(int); plg = np.round(cen[gidx][np.arange(len(gidx)), axg], 3)
for key in set(zip(axg.tolist(), sgg.tolist(), plg.tolist())):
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
        c3 = np.zeros(3); c3[key[0]] = key[2]; c3[1 - key[0]] = cb; c3[2] = cz; C3.append(c3)
print('roundels', sum(len(v) for v in ROUND.values()))

# ---------------------------------------------------------------- planar patches
kmap = {(1, 1): 0, (0, -1): 1, (1, -1): 2, (0, 1): 3}      # (axis, sign) -> shaft face index (normal +y,-x,-y,+x)
bidx = np.nonzero(isbrick & flat)[0]
ax = np.abs(nrm[bidx]).argmax(1); sg_ = np.sign(nrm[bidx][np.arange(len(bidx)), ax]).astype(int)
pl = np.round(cen[bidx][np.arange(len(bidx)), ax], 3)
keys = {}
for q in range(len(bidx)): keys.setdefault((int(ax[q]), int(sg_[q]), float(pl[q])), []).append(bidx[q])
soupP = []; soupC = []
tt = time.time()
ONLY = os.environ.get('ONLY')
for (A, S, P), idx in sorted(keys.items()):
    if ONLY and str(P) not in ONLY.split(','): continue
    k = kmap[(A, S)]; idx = np.array(idx); nvec = np.zeros(3); nvec[A] = S
    P3 = V[F[idx]]                                              # (n,3,3)
    U = P3 @ RV[k]; Zc = P3[:, :, 2]
    Pv_ = P3.reshape(-1, 3); Uv_ = U.reshape(-1); Zv_ = Zc.reshape(-1); dv_ = Pv_ @ nvec
    sol_ = np.linalg.lstsq(np.c_[np.ones(len(dv_)), Zv_, Uv_], dv_, rcond=None)[0]
    dev = np.abs(np.c_[np.ones(len(dv_)), Zv_, Uv_] @ sol_ - dv_).max()
    polys = shapely.polygons(np.stack([U, Zc], 2))              # CCW in (u,z) since RV x z = n
    ok = shapely.area(polys) > 0
    Rg = shapely.union_all(polys[ok]); Rg = shapely.make_valid(Rg)
    shapely.prepare(Rg)
    u0, z0, u1, z1 = Rg.bounds
    j0 = int(np.floor((z0 - ZB0) / H)) - 1; j1 = int(np.ceil((z1 - ZB0) / H)) + 1
    rect_pieces = []
    strip_polys = []; strip_meta = []
    def lines(par, ulo, uhi):
        m0 = int(np.floor((ulo - PHASE[k]) / BL - 0.5 * par)) - 1; m1 = int(np.ceil((uhi - PHASE[k]) / BL - 0.5 * par)) + 1
        return np.arange(m0, m1 + 1), (np.arange(m0, m1 + 1) + 0.5 * par) * BL + PHASE[k]
    for j in range(j0, j1 + 1):
        zj = ZB0 + H * j; zj1 = zj + H; p = j % 2
        ms, xs = lines(p, u0 - 0.02, u1 + 0.02)
        for q in range(len(ms) - 1):
            rect_pieces.append((0, j, int(ms[q]), xs[q] + G, xs[q + 1] - G, zj + G, zj1 - G))    # brick
            rect_pieces.append((1, j, int(ms[q]), xs[q] - G, xs[q] + G, zj + G, zj1 - G))        # head joint
        pb = (j - 1) % 2
        msb, xsb = lines(pb, u0 - 0.02, u1 + 0.02)
        ul, ur = min(xs[0], xsb[0]) - G, max(xs[-1], xsb[-1]) + G
        bot = [(ul, zj - G)] + [(x + dx, zj - G) for x in xsb for dx in (-G, G)] + [(ur, zj - G)]
        top = [(x + dx, zj + G) for x in xs for dx in (-G, G)][::-1]
        strip_polys.append(Polygon(bot + [(ur, zj + G)] + top + [(ul, zj + G)])); strip_meta.append(j)
    RP = np.array([r[3:] for r in rect_pieces])
    boxes = shapely.box(RP[:, 0], RP[:, 2], RP[:, 1], RP[:, 3])
    inside = shapely.contains(Rg, boxes); touch = shapely.intersects(Rg, boxes) & ~inside
    TRI = []; KIM = []; PCN = []
    ii = np.nonzero(inside)[0]
    x0, x1, zz0, zz1 = RP[ii, 0], RP[ii, 1], RP[ii, 2], RP[ii, 3]
    t1 = np.stack([np.stack([x0, zz0], 1), np.stack([x1, zz0], 1), np.stack([x1, zz1], 1)], 1)
    t2 = np.stack([np.stack([x0, zz0], 1), np.stack([x1, zz1], 1), np.stack([x0, zz1], 1)], 1)
    kim = np.array([[rect_pieces[i][0], rect_pieces[i][1], rect_pieces[i][2]] for i in ii]).reshape(-1, 3)
    pcn = np.stack([(x0 + x1) / 2, (zz0 + zz1) / 2], 1)
    TRI += [t1, t2]; KIM += [kim, kim]; PCN += [pcn, pcn]
    tj = np.nonzero(touch)[0]
    clipped = shapely.intersection(boxes[tj], Rg)
    sclip = shapely.intersection(np.array(strip_polys, dtype=object), Rg)
    def add_geoms(geoms, kims):
        parts = []
        for g, kim_ in zip(geoms, kims):
            if g.is_empty: continue
            for pg in shapely.get_parts(g):
                if pg.geom_type == 'Polygon' and pg.area > 1e-12: parts.append((pg, kim_))
        if not parts: return
        gs = np.array([p for p, _ in parts], dtype=object)
        tris = shapely.constrained_delaunay_triangles(gs)
        for tg, (pg, kim_) in zip(tris, parts):
            for tp in shapely.get_parts(tg):
                c = np.array(tp.exterior.coords)[:3]
                a = (c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) - (c[1, 1] - c[0, 1]) * (c[2, 0] - c[0, 0])
                if abs(a) < 1e-15: continue
                if a < 0: c = c[[0, 2, 1]]
                TRI.append(c[None]); KIM.append(np.array([kim_])); PCN.append(np.array([[pg.centroid.x, pg.centroid.y]]))
    add_geoms(clipped, [[rect_pieces[i][0], rect_pieces[i][1], rect_pieces[i][2]] for i in tj])
    add_geoms(sclip, [[2, j, 0] for j in strip_meta])
    TRI = np.concatenate(TRI); KIM = np.concatenate(KIM); PCN = np.concatenate(PCN)
    off = float(np.median(dv_)); offv = off
    Pn = TRI[:, :, 0:1] * RV[k][None, None, :] + TRI[:, :, 1:2] * EZ[None, None, :] + offv * nvec[None, None, :]
    cen2 = PCN; kind = KIM[:, 0]; ci = KIM[:, 1]; mi = KIM[:, 2]
    cols = brick_colour(cen2[:, 0], cen2[:, 1], np.full(len(cen2), k), ci, mi, shade=(0.93 if abs(P) < 0.5 else 1.0))
    for (cb, cz, rin, rout) in ROUND.get((A, S, P), []):
        pc3 = (PCN[:, 0:1] * RV[k][None, :] + PCN[:, 1:2] * EZ[None, :] + off * nvec[None, :]); rr = np.hypot(pc3[:, 1 - A] - cb, pc3[:, 2] - cz)
        gm = (kind == 0) & (rr > rin - 2e-4) & (rr < rout)
        if gm.any(): cols[gm] = tan_colour(ci[gm], mi[gm], np.full(gm.sum(), k))
    cols[kind != 0] = MORTAR
    soupP.append(Pn); soupC.append(np.repeat(cols[:, None, :], 3, 1))
    print('  group', (A, S, P), len(idx), '->', len(Pn), 'tris, bricks inside/touch', len(ii), len(tj), 'plane dev %.1e' % dev, round(time.time() - tt, 1), flush=True); tt = time.time()

# ---------------------------------------------------------------- curved reveals: flat colour per (course, arc cell), no joints
cidx = np.nonzero(isbrick & ~flat)[0]
if len(cidx) and not ONLY:
    n_ = nrm[cidx]; p_ = cen[cidx]
    axis = np.where(np.abs(n_[:, 1]) < np.abs(n_[:, 0]), 1, 0)
    along = np.where(axis == 0, p_[:, 0], p_[:, 1])
    th = np.arctan2(n_[:, 2], np.where(axis == 1, n_[:, 0], n_[:, 1]))
    ci = np.floor(along / BL).astype(np.int64); cj = np.floor(th * 0.11 / H).astype(np.int64)
    cols = brick_colour(p_[:, 0], p_[:, 2], np.full(len(cidx), 5), cj, ci, shade=0.88)
    # near-flat facets (tilt < 8 degrees) belong to the brick plane: continue the brick grid colours (same hash as the tiling), no cell-noise wedges
    mx_ = np.abs(n_).max(1); axn = np.abs(n_[:, :2]).argmax(1); nf_ = (mx_ > 0.99) & (np.abs(n_[:, 2]) < 0.15)
    for (A_, S_), k_ in kmap.items():
        sel_ = nf_ & (axn == A_) & (np.sign(n_[np.arange(len(n_)), A_]) == S_)
        if not sel_.any(): continue
        tm_ = p_[sel_] @ RV[k_]; zm_ = p_[sel_, 2]; zf_ = (zm_ - ZB0) / H; i2 = np.floor(zf_).astype(np.int64); xj_ = (tm_ - PHASE[k_]) / BL - 0.5 * (i2 % 2); m2 = np.floor(xj_).astype(np.int64)
        c_ = brick_colour(tm_, zm_, np.full(sel_.sum(), k_), i2, m2, shade=np.where(np.abs(p_[sel_, A_]) < 0.5, 0.93, 1.0)[:, None])
        dzm_ = np.minimum(zf_ - i2, 1 - (zf_ - i2)) * H; dtm_ = np.minimum(xj_ - m2, 1 - (xj_ - m2)) * BL
        c_[(dzm_ < G) | (dtm_ < G)] = MORTAR
        cols[sel_] = c_
    # bevelled roundel rings (warm gold facets): tan, one colour per 15 degree sector around their roundel
    from scipy.spatial import cKDTree
    c3t = cKDTree(np.array(C3)); dist, ni = c3t.query(p_)
    gg = (isgold[cidx] | (dist < 0.06)) & ~nf_
    cc3 = np.array(C3)[ni]; dv = p_ - cc3; aa = np.arctan2(dv[:, 2], np.where(np.abs(n_[:, 0]) > np.abs(n_[:, 1]), dv[:, 1], dv[:, 0]))
    sect = np.floor(aa / np.radians(20)).astype(np.int64)
    cols[gg] = tan_colour(sect[gg], ni[gg], np.full(gg.sum(), 6))
    soupP.append(V[F[cidx]]); soupC.append(np.repeat(cols[:, None, :], 3, 1))
# ---------------------------------------------------------------- teal vault: one smooth tile colour
Cn = C.copy()
tv = np.unique(F[isteal].ravel()); Cn[tv] = np.array([104., 146., 138.])
print('teal vertices recoloured', len(tv))
keep = ~isbrick if not ONLY else np.ones(len(F), bool)
Fk_ = F[keep]; used = np.unique(Fk_); rm = -np.ones(len(V), np.int64); rm[used] = np.arange(len(used))
np.savez('arc_brick3.npz', V=V[used], C=Cn[used].astype(np.uint8), F=rm[Fk_])
np.savez('arc_soup3.npz', P=np.concatenate(soupP), C=np.concatenate(soupC))
print('base faces kept', len(Fk_), 'soup tris', sum(len(p) for p in soupP), round(time.time() - t0, 1))
