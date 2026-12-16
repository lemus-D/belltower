
# ============================================================ part 2: seam + merge
d = np.load(OUTDIR + 'w/model_col.npz')
VB = d['V'].astype(np.float32).astype(np.float64); FB = d['F'].astype(np.int64); colB = d['col'].astype(np.uint8); clsB = d['cls']
# remove the stub's top cap
zz = VB[FB][:, :, 2]
cap = (np.abs(zz - ZC) < 1e-6).all(1)
print('cap tris removed', cap.sum())
FB = FB[~cap]; colB = colB[~cap]
used = np.unique(FB); remap = -np.ones(len(VB), np.int64); remap[used] = np.arange(len(used)); VB = VB[used]; FB = remap[FB]
eB = np.concatenate([FB[:, [0, 1]], FB[:, [1, 2]], FB[:, [2, 0]]])
key = np.sort(eB, 1); uk, inv, cn = np.unique(key[:, 0] * len(VB) + key[:, 1], return_inverse=True, return_counts=True)
bB = cn[inv.ravel()] == 1                        # directed boundary edges (u,v) as they appear in their triangle
print('B boundary edges', bB.sum())
bdirB = eB[bB]; triB = (np.nonzero(bB)[0] % len(FB))

Wd = RECT['px'] - RECT['nx']; Hd = RECT['py'] - RECT['ny']


def sparam(P):
    """perimeter parameter of points on the rectangle; nan if not on it"""
    x, y = P[:, 0], P[:, 1]; tol = 2e-7
    s = np.full(len(P), np.nan)
    on1 = np.abs(y - RECT['ny']) < tol; on2 = np.abs(x - RECT['px']) < tol; on3 = np.abs(y - RECT['py']) < tol; on4 = np.abs(x - RECT['nx']) < tol
    s[on1] = (x - RECT['nx'])[on1]
    s[on2] = (Wd + (y - RECT['ny']))[on2]
    s[on3] = (Wd + Hd + (RECT['px'] - x))[on3]
    s[on4] = (2 * Wd + Hd + (RECT['py'] - y))[on4]
    s[on1 & on4] = 0.0
    return s


def pos_of_s(s):
    s = np.asarray(s, float); P = np.zeros((len(s), 3)); P[:, 2] = ZC
    a = s < Wd; b = (s >= Wd) & (s < Wd + Hd); c = (s >= Wd + Hd) & (s < 2 * Wd + Hd); dd = s >= 2 * Wd + Hd
    P[a, 0] = RECT['nx'] + s[a]; P[a, 1] = RECT['ny']
    P[b, 0] = RECT['px']; P[b, 1] = RECT['ny'] + (s[b] - Wd)
    P[c, 0] = RECT['px'] - (s[c] - Wd - Hd); P[c, 1] = RECT['py']
    P[dd, 0] = RECT['nx']; P[dd, 1] = RECT['py'] - (s[dd] - 2 * Wd - Hd)
    return P.astype(np.float32).astype(np.float64)


perim = 2 * (Wd + Hd)
svB = np.unique(bdirB); sB = sparam(VB[svB]); assert not np.isnan(sB).any(), 'B seam off rectangle'
sA = sparam(Y[sv]); print('A seam nan', np.isnan(sA).sum()); assert not np.isnan(sA).any()
ordA = np.argsort(sA); sAo = sA[ordA]; cAo = C[sv][ordA]
rs = np.round(sAo * 1e7).astype(np.int64)
us, first, inv2 = np.unique(rs, return_index=True, return_inverse=True)
inv2 = inv2.ravel()
cm = np.zeros((len(us), 3)); np.add.at(cm, inv2, cAo); cm /= np.bincount(inv2, minlength=len(us))[:, None]
s_unique = sAo[first]


def acolor(s):
    s = np.asarray(s, float)
    out = np.zeros((len(s), 3))
    for k in range(3):
        out[:, k] = np.interp(s, s_unique, cm[:, k], period=perim)
    return out


allS = np.unique(np.round(np.concatenate([sA, sB]) * 1e7).astype(np.int64)) / 1e7
allS = allS[(allS >= 0) & (allS < perim)]
Pcan = pos_of_s(allS)
print('seam points', len(allS))


def canon_index(s):
    return np.searchsorted(allS, np.round(s * 1e7) / 1e7 - 1e-9)


Y[sv] = Pcan[canon_index(sA)]
C[sv] = acolor(sA)
VB[svB] = Pcan[canon_index(sB)]


def split_edges(V, F, bdir, tri):
    """split boundary edges at the canonical seam points."""
    su = sparam(V[bdir[:, 0]]); sv_ = sparam(V[bdir[:, 1]])
    newF = []; newattr = []; newpos = {}
    drop = np.zeros(len(F), bool)
    for (u, v), t, a, b in zip(bdir, tri, su, sv_):
        if abs(a - b) > perim / 2:                    # wraps through s=0
            if a > b: b = b + perim
            else: a = a + perim
        lo, hi = (a, b) if a < b else (b, a)
        cand = np.concatenate([allS, allS + perim])
        sel = np.nonzero((cand > lo + 1e-8) & (cand < hi - 1e-8))[0]
        if len(sel) == 0: continue
        sl = cand[sel]
        order = np.argsort(sl) if a < b else np.argsort(-sl)
        pts = [int(sel[i] % len(allS)) for i in order]
        tri_v = F[t]; k0 = int(np.nonzero(tri_v == u)[0][0]); assert tri_v[(k0 + 1) % 3] == v
        w = tri_v[(k0 + 2) % 3]
        ids = []
        for k in pts:
            if k not in newpos: newpos[k] = len(V) + len(newpos)
            ids.append(newpos[k])
        chain = [u] + ids + [v]
        for p, q in zip(chain[:-1], chain[1:]):
            newF.append((p, q, w)); newattr.append(t)
        drop[t] = True
    ks = sorted(newpos, key=lambda k: newpos[k])
    Vn = np.vstack([V, Pcan[ks]]) if ks else V
    return Vn, newF, newattr, drop, newpos, ks


eA = np.concatenate([F4[:, [0, 1]], F4[:, [1, 2]], F4[:, [2, 0]]])
keyA = np.sort(eA, 1); kk = keyA[:, 0] * len(Y) + keyA[:, 1]
sk = np.sort(seamA, 1)
isb = np.isin(kk, sk[:, 0] * len(Y) + sk[:, 1])
bdirA = eA[isb]; triA = np.nonzero(isb)[0] % len(F4)
YA, newFA, newattrA, dropA, newposA, ksA = split_edges(Y, F4, bdirA, triA)
CA = np.vstack([C, acolor(allS[ksA])]) if ksA else C
F4n = np.vstack([F4[~dropA], np.array(newFA, dtype=np.int64).reshape(-1, 3)])
print('A: split ->', len(newFA), 'tris; new verts', len(newposA))
VB2, newFB, newattrB, dropB, newposB, ksB = split_edges(VB, FB, bdirB, triB)
FBn = np.vstack([FB[~dropB], np.array(newFB, dtype=np.int64).reshape(-1, 3)])
colBn = np.vstack([colB[~dropB], colB[np.array(newattrB, dtype=np.int64)].reshape(-1, 3)])
print('B: split ->', len(newFB), 'tris; new verts', len(newposB))

Vc = VB2[FBn].reshape(-1, 3); Cc = np.repeat(colBn, 3, axis=0).astype(np.float64)
sc = sparam(Vc); onseam = (~np.isnan(sc)) & (np.abs(Vc[:, 2] - ZC) < 1e-6)
Cc[onseam] = acolor(sc[onseam])
Cc = np.clip(np.round(Cc), 0, 255).astype(np.uint8)
CAu = np.clip(np.round(CA), 0, 255).astype(np.uint8)

Vall = np.vstack([YA, Vc]).astype(np.float32)
Call = np.vstack([CAu, Cc])
Fall = np.vstack([F4n, (len(YA) + np.arange(len(Vc))).reshape(-1, 3)])
dt = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
rec = np.zeros(len(Vall), dt); rec['x'], rec['y'], rec['z'] = Vall[:, 0], Vall[:, 1], Vall[:, 2]; rec['r'], rec['g'], rec['b'] = Call[:, 0], Call[:, 1], Call[:, 2]
urec, first, inv = np.unique(rec, return_index=True, return_inverse=True)
Fw = inv.ravel()[Fall]
deg = (Fw[:, 0] == Fw[:, 1]) | (Fw[:, 1] == Fw[:, 2]) | (Fw[:, 0] == Fw[:, 2])
print('degenerate after weld', deg.sum())
Fw = Fw[~deg]
used = np.unique(Fw); rm = -np.ones(len(urec), np.int64); rm[used] = np.arange(len(used)); urec = urec[used]; Fw = rm[Fw]
print('final verts', len(urec), 'tris', len(Fw), time.time() - t0)
np.savez(OUTDIR + 'w/final_local.npz', rec=urec, F=Fw)

R, ce2 = frame(); R = np.asarray(R)
Xl = np.stack([urec['x'], urec['y'], urec['z']], 1).astype(np.float64)
Xw = Xl @ R + ce2
vd = np.zeros(len(Xw), dt); vd['x'], vd['y'], vd['z'] = Xw[:, 0], Xw[:, 1], Xw[:, 2]; vd['r'], vd['g'], vd['b'] = urec['r'], urec['g'], urec['b']
fd = np.zeros(len(Fw), np.dtype([('n', 'u1'), ('i', '<i4', 3)])); fd['n'] = 3; fd['i'] = Fw
hdr = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
       'property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n') % (len(Xw), len(Fw))
with open(OUTDIR + 'v5_step1.ply', 'wb') as f:
    f.write(hdr.encode()); f.write(vd.tobytes()); f.write(fd.tobytes())
print('wrote v5_step1.ply')
