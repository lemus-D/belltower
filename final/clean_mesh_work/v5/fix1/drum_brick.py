"""fix1/drum_brick.py - the plain pink drum cylinder above the belfry deck (r=0.222, z 4.44..4.66) gets the same running-bond brick as the shaft.
Input arc_brick3.npz  ->  drum_base.npz (V,C,F without the drum wall faces) + drum_soup.npz (sliced bricks, flat colours)."""
import sys, time
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np
from geom import *
exec(open('arc_brick3.py').read().split('# ---------------------------------------------------------------- slicing')[0].split("t0 = time.time()")[0].split('import numpy as np')[0]) if False else None
t0 = time.time()
d = np.load('arc_brick3.npz'); V = d['V'].astype(np.float64); C = d['C'].astype(np.float64); F = d['F'].astype(np.int64)
BL = 0.0268; NCOURSE = int(round(((ZT - HS) - ZL) / 0.0100)); H = ((ZT - HS) - ZL) / NCOURSE; G = 0.0006; ZB0 = ZL
BASE = np.array([132., 106., 102.]); MORTAR = np.array([178., 170., 160.])
RD = 0.222
rad = np.hypot(V[:, 0], V[:, 1])
Y = V[F]; cen = Y.mean(1); nrm = np.cross(Y[:, 1] - Y[:, 0], Y[:, 2] - Y[:, 0]); nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-30
wall = (np.abs(rad[F] - RD) < 6e-4).all(1) & (np.abs(nrm[:, 2]) < 0.1) & (cen[:, 2] > 4.43) & (cen[:, 2] < 4.70)
print('drum wall faces', wall.sum(), 'z range', Y[wall][:, :, 2].min(), Y[wall][:, :, 2].max(), 'colour', C[F[wall]].mean((0, 1)).round())
def slice_plane(V, F, nvec, dd, eps=1e-6):
    s = V @ nvec - dd
    sg = np.where(np.abs(s) < eps, 0, np.sign(s)).astype(np.int8)
    a, b, cc = F[:, 0], F[:, 1], F[:, 2]
    sa, sb, sc = sg[a], sg[b], sg[cc]
    cross = np.stack([sa * sb == -1, sb * sc == -1, sc * sa == -1], 1); ncr = cross.sum(1)
    if ncr.sum() == 0: return V, F
    e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    ce = e[cross]; ces = np.sort(ce, 1)
    key = ces[:, 0] * len(V) + ces[:, 1]; uk, ui, inv = np.unique(key, return_index=True, return_inverse=True)
    A = ces[ui, 0]; B = ces[ui, 1]; t = s[A] / (s[A] - s[B])
    newP = V[A] + t[:, None] * (V[B] - V[A]); newid = len(V) + np.arange(len(uk))
    emid = np.full((len(F), 3), -1, np.int64); emid[cross] = newid[inv.ravel()]
    V = np.vstack([V, newP]); keep = ncr == 0; out = [F[keep]]
    t2 = np.nonzero(ncr == 2)[0]
    if len(t2):
        Ft = F[t2]; Et = emid[t2]; cr = cross[t2]
        vi = np.where(cr[:, 0] & cr[:, 2], 0, np.where(cr[:, 0] & cr[:, 1], 1, 2)); ar_ = np.arange(len(t2))
        v = Ft[ar_, vi]; aa = Ft[ar_, (vi + 1) % 3]; bb = Ft[ar_, (vi + 2) % 3]; p = Et[ar_, vi]; q = Et[ar_, (vi + 2) % 3]
        out += [np.stack([v, p, q], 1), np.stack([p, aa, bb], 1), np.stack([p, bb, q], 1)]
    t1 = np.nonzero(ncr == 1)[0]
    if len(t1):
        Ft = F[t1]; Et = emid[t1]; cr = cross[t1]; ei = np.argmax(cr, 1); ar_ = np.arange(len(t1))
        aa = Ft[ar_, ei]; bb = Ft[ar_, (ei + 1) % 3]; c_ = Ft[ar_, (ei + 2) % 3]; m = Et[ar_, ei]
        out += [np.stack([aa, m, c_], 1), np.stack([m, bb, c_], 1)]
    return V, np.concatenate(out)
Vc = V.copy(); Fw = F[wall]
zs = V[Fw.ravel(), 2]; zlo, zhi = zs.min() - 1e-3, zs.max() + 1e-3
for j in range(int(np.floor((zlo - ZB0) / H)), int(np.ceil((zhi - ZB0) / H)) + 1):
    for dz in (-G, G):
        z = ZB0 + H * j + dz
        if zlo < z < zhi: Vc, Fw = slice_plane(Vc, Fw, np.array([0, 0, 1.0]), z)
NB = 52
Pc = Vc[Fw].mean(1); row = np.floor((Pc[:, 2] - ZB0) / H).astype(np.int64)
outF = []
for par in (0, 1):
    Fq = Fw[(row % 2) == par]
    for m in range(NB // 2):                       # planes through the axis (each cuts both sides; NB even so the opposite joint is also a joint)
        th = 2 * np.pi * (m + 0.5 * par) / NB
        n_ = np.array([-np.sin(th), np.cos(th), 0.0])
        for dd in (-G, G): Vc, Fq = slice_plane(Vc, Fq, n_, dd)
    outF.append(Fq)
Fw = np.concatenate(outF)
P = Vc[Fw]; pc = P.mean(1); i_ = np.floor((pc[:, 2] - ZB0) / H).astype(np.int64); fz = (pc[:, 2] - ZB0) / H - i_
ang = np.arctan2(pc[:, 1], pc[:, 0]); xa = ang / (2 * np.pi) * NB - 0.5 * (i_ % 2); mi = np.floor(xa).astype(np.int64); fa = xa - mi
dz_ = np.minimum(fz, 1 - fz) * H; dt_ = np.minimum(fa, 1 - fa) * (2 * np.pi * RD / NB)
mort = (dz_ < G + 1e-7) | (dt_ < G + 1e-7)
def lowfreq(t, z):
    def vn(sc, seed):
        a, b = t / sc, z / sc; ia, ib = np.floor(a).astype(np.int64), np.floor(b).astype(np.int64); fa_, fb = a - ia, b - ib
        fa_ = fa_ * fa_ * (3 - 2 * fa_); fb = fb * fb * (3 - 2 * fb)
        h = lambda i, j: hash01(i + 1000, j + 1000, seed * 7 + 9)
        return (h(ia, ib) * (1 - fa_) * (1 - fb) + h(ia + 1, ib) * fa_ * (1 - fb) + h(ia, ib + 1) * (1 - fa_) * fb + h(ia + 1, ib + 1) * fa_ * fb) - 0.5
    v = 0.10 * vn(0.22, 1) + 0.08 * vn(0.55, 2); return np.stack([1 + v, 1 + 0.9 * v, 1 + 0.9 * v], 1)
k = np.full(len(pc), 7); mm = np.mod(mi, NB)
u1, u2, u3, u4 = [hash01(k, i_, mm, q) for q in (1, 2, 3, 4)]
cols = BASE[None] * lowfreq(ang * RD, pc[:, 2]) * (1 + 0.16 * (u1 - 0.5))[:, None] + np.stack([22 * (u2 - 0.5), 12 * (u3 - 0.5), 12 * (u3 - 0.5) + 6 * (u2 - 0.5)], 1)
cols = np.where((u4 < 0.10)[:, None], cols * 0.80, cols); cols = np.where((u4 > 0.93)[:, None], cols + np.array([22, 16, 6]), cols)
cols = np.clip(cols, 0, 255); cols[mort] = MORTAR
keep = ~wall; Fk = F[keep]; used = np.unique(Fk); rm = -np.ones(len(V), np.int64); rm[used] = np.arange(len(used))
np.savez('drum_base.npz', V=V[used], C=C[used].astype(np.uint8), F=rm[Fk])
np.savez('drum_soup.npz', P=P, C=np.repeat(cols[:, None, :], 3, 1))
print('drum tris', len(P), round(time.time() - t0, 1))
