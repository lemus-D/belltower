"""Stage 1: split v5_step1 (local frame copy w/final_local.npz) into  LOW (model, z<=ZC)  and  UP (v4 belfry etc, clipped at ZT, bottom of kept part snapped to the clean planes).
Writes prep.npz: low (Y,C,F), up (Y,C,F), seam loops (per face t lists + colours) for z=ZC and z=ZT."""
import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np, time
from geom import *
t0 = time.time()
d = np.load(V5 + 'w/final_local.npz'); r = d['rec']; F = d['F'].astype(np.int64)
Y = np.c_[r['x'], r['y'], r['z']].astype(np.float64); C = np.c_[r['r'], r['g'], r['b']].astype(np.float64)
zz = Y[F][:, :, 2]
low = (zz <= ZC + 1e-5).all(1)
FL = F[low]; FU = F[~low]
# clip the step-1 shaft stub above the deck at z=ZLC (keep below); it is rebuilt by wall.py in the same brick style
ZLC = ZL - HS
PL = Y[FL]; zmax = PL[:, :, 2].max(1); chb = np.maximum(np.abs(PL[:, :, 0]), np.abs(PL[:, :, 1])).max(1)
sel = (chb < 0.36) & (zmax > ZLC + 1e-9)
S = FL[sel]; FLkeep = FL[~sel]
belowv = Y[:, 2] <= ZLC
cntb = belowv[S].sum(1)
Sin = S[cntb == 3]; Scross = S[(cntb == 1) | (cntb == 2)]
nY = []; nC = []; nF = []; baseL = len(Y)
def cutl(a, b):
    za, zb = Y[a, 2], Y[b, 2]
    if za > zb or (za == zb and a > b): a, b = b, a
    s_ = (ZLC - Y[a, 2]) / (Y[b, 2] - Y[a, 2]); p_ = Y[a] + s_ * (Y[b] - Y[a]); p_[2] = ZLC
    idx = baseL + len(nY); nY.append(p_); nC.append(C[a] + s_ * (C[b] - C[a])); return idx
for tri in Scross:
    bl = belowv[tri]
    if bl.sum() == 1:
        i = int(np.argmax(bl)); p_, q_, r_ = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
        nF.append((p_, cutl(p_, q_), cutl(r_, p_)))
    else:
        i = int(np.argmin(bl)); p_, q_, r_ = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
        c1 = cutl(r_, p_); c2 = cutl(p_, q_)
        nF.append((q_, r_, c1)); nF.append((q_, c1, c2))
Y = np.vstack([Y, np.array(nY).reshape(-1, 3)]); C = np.vstack([C, np.array(nC).reshape(-1, 3)])
FL = np.vstack([FLkeep, Sin, np.array(nF, dtype=np.int64).reshape(-1, 3)])
print('stub clipped: removed', len(S) - len(Sin) - len(Scross), 'crossing', len(Scross))
print('low', len(FL), 'up', len(FU))

# ---- clip UP at z=ZT (keep z>=ZT)
above = Y[:, 2] >= ZT
cnt = above[FU].sum(1)
Fkeep = FU[cnt == 3]; cross = FU[(cnt == 1) | (cnt == 2)]
print('up fully above', len(Fkeep), 'crossing', len(cross))
newY = []; newC = []; newF = []
base = len(Y)


def cutv(a, b):
    """point on edge a-b at z=ZT; canonical (independent of edge direction)."""
    za, zb = Y[a, 2], Y[b, 2]
    if za > zb or (za == zb and a > b): a, b = b, a
    s = (ZT - Y[a, 2]) / (Y[b, 2] - Y[a, 2])
    p = Y[a] + s * (Y[b] - Y[a]); p[2] = ZT
    c = C[a] + s * (C[b] - C[a])
    idx = base + len(newY); newY.append(p); newC.append(c); return idx
for tri in cross:
    ab = above[tri]
    if ab.sum() == 1:
        i = int(np.argmax(ab)); p, q, rr = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
        newF.append((p, cutv(p, q), cutv(rr, p)))
    else:
        i = int(np.argmin(ab)); p, q, rr = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
        c1 = cutv(rr, p); c2 = cutv(p, q)
        newF.append((q, rr, c1)); newF.append((q, c1, c2))
Y = np.vstack([Y, np.array(newY).reshape(-1, 3)]); C = np.vstack([C, np.array(newC).reshape(-1, 3)])
FU = np.vstack([Fkeep, np.array(newF, dtype=np.int64).reshape(-1, 3)])
# ---- drop everything not connected to the main upper body (stray bits that were below ZT)
used = np.unique(FU)
# ---- snap vertices near the cut onto the clean planes (ramped over 0.02 above ZT); returns new positions
RAMP = 0.02


def snap(P):
    P = P.copy(); z = P[:, 2]
    w = np.clip(1 - (z - ZT) / RAMP, 0, 1); w = w * w * (3 - 2 * w)
    act = (z >= ZT - 1e-9) & (w > 0)
    idx = np.nonzero(act)[0]
    if len(idx) == 0: return P
    D = np.stack([P[idx] @ NV[k] - s_of(k, z[idx]) for k in range(4)], 1)
    kk = np.argmin(np.abs(D), 1); dmin = D[np.arange(len(idx)), kk]
    ok = np.abs(dmin) < 0.004
    for k in range(4):
        m = ok & (kk == k); ii = idx[m]
        if not len(ii): continue
        Q = P[ii]; zz_ = Q[:, 2]; ww = w[ii]
        Q = Q - (dmin[m] * ww)[:, None] * NV[k][None]                                   # onto the plane
        tt = Q @ RV[k]; tl, tr = t_range(k, zz_)
        tn = np.clip(tt, tl, tr); tn = tt + ww * (tn - tt)
        Q = Q + (tn - tt)[:, None] * RV[k][None]
        P[ii] = Q
    # rounded corners: anything within CR of two adjacent planes collapses onto the corner line
    CR = 0.014
    for k in range(4):
        k2 = (k + 1) % 4
        a = np.abs(D[:, k]) < CR; b = np.abs(D[:, k2]) < CR
        m = a & b & (D[:, k] > -CR) & (D[:, k2] > -CR)
        ii = idx[m]
        if not len(ii): continue
        zz_ = z[ii]; ww = w[ii]
        corner = s_of(k, zz_)[:, None] * NV[k][None] + s_of(k2, zz_)[:, None] * NV[k2][None] + zz_[:, None] * EZ[None]
        P[ii] = P[ii] + ww[:, None] * (corner - P[ii])
    return P
Yu = Y.copy()
m = np.zeros(len(Y), bool); m[np.unique(FU)] = True
Yu[m] = snap(Y[m])
print('snapped', (np.abs(Yu - Y).max(1) > 1e-9).sum(), 'max move', np.abs(Yu - Y).max())
Y = Yu
# loops
def loop_pts(Yv, Fv, sel_fn, label):
    """boundary (position space) vertices selected by sel_fn -> per face (P, colour, t) sorted by t, with exact points"""
    key = np.round(Yv / 1e-6).astype(np.int64); uk_, inv_ = np.unique(key, axis=0, return_inverse=True); inv_ = inv_.ravel()
    Fw_ = inv_[Fv]
    e = np.sort(np.concatenate([Fw_[:, [0, 1]], Fw_[:, [1, 2]], Fw_[:, [2, 0]]]), 1)
    ue, c = np.unique(e, axis=0, return_counts=True); bnd = np.unique(ue[c == 1])
    used_v = np.unique(Fv); pid_of = inv_[used_v]
    out = []
    for k in range(4):
        # representative record per boundary position, selected by sel_fn on the position
        bpos = uk_[bnd] * 1e-6
        ok = sel_fn(bpos, k)
        wanted = set(bnd[ok].tolist())
        recs = [(pid, v) for pid, v in zip(pid_of, used_v) if pid in wanted]
        recs.sort(); first = {}
        for pid, v in recs: first.setdefault(pid, v)
        idx = np.array(list(first.values()), dtype=np.int64)
        P = Yv[idx]; t = P @ RV[k]; o = np.argsort(t)
        P = P[o]; t = t[o]; col = C[idx][o]
        tl, tr = t_range(k, P[:, 2].mean())
        print(' ', label, 'face', NAMES[k], 'verts', len(P), 't', t[0], t[-1], 'corner', tl, tr, 'z', P[:, 2].min(), P[:, 2].max())
        out.append((P, col, t))
    return out
def sel_lower(bpos, k):
    d = bpos @ NV[k] - s_of(k, bpos[:, 2])
    return (np.abs(d) < 2e-6) & (np.abs(bpos[:, 2] - ZLC) < 1e-6)
def sel_upper(bpos, k):
    d = bpos @ NV[k] - s_of(k, bpos[:, 2])
    return (np.abs(d) < 2e-6) & (np.abs(bpos[:, 2] - ZT) < 1e-6)
print('lower seam'); LS = loop_pts(Y, FL, sel_lower, 'ls')
print('upper seam'); US = loop_pts(Y, FU, sel_upper, 'us')
np.savez(S2 + 'prep.npz', Y=Y, C=C, FL=FL, FU=FU,
         **{'ls_P%d' % k: LS[k][0] for k in range(4)}, **{'ls_c%d' % k: LS[k][1] for k in range(4)}, **{'ls_t%d' % k: LS[k][2] for k in range(4)},
         **{'us_P%d' % k: US[k][0] for k in range(4)}, **{'us_c%d' % k: US[k][1] for k in range(4)}, **{'us_t%d' % k: US[k][2] for k in range(4)})
print('done', time.time() - t0)
