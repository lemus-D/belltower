"""Step 3, stage D: close the 4 clock-hole loops in the wall (short hidden tube + planar cap behind each clock), check / fix orientation,
write v5_step3.ply (COLMAP frame, same vertex/face layout as v4) and a watertightness report."""
import sys, time, json
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s3'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2')
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v3')
import numpy as np, triangle as tr
import scipy.sparse as sp, scipy.sparse.csgraph as cg
from geom import *
import load
from common2 import frame
t0 = time.time()
SRC = sys.argv[1] if len(sys.argv) > 1 else V5 + 's3/v5_step3_raw_local.npz'
OUT = sys.argv[2] if len(sys.argv) > 2 else V5 + 'v5_step3.ply'
d = np.load(SRC); V = d['V'].astype(np.float64); C = d['C']; F = d['F'].astype(np.int64); nn = int(d['n_noclk'])
Fn = F[:nn]; Fc = F[nn:]
# ---- boundary loops (position space) of the non-clock part
pk = np.rint(V * 1e6).astype(np.int64); _, pid = np.unique(pk, axis=0, return_inverse=True); pid = pid.ravel()
he = np.concatenate([Fn[:, [0, 1]], Fn[:, [1, 2]], Fn[:, [2, 0]]])
hp = pid[he]; lo = np.minimum(hp[:, 0], hp[:, 1]); hi = np.maximum(hp[:, 0], hp[:, 1])
key = lo * (pid.max() + 1) + hi; uq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); inv = inv.ravel()
bnd = he[cnt[inv] == 1]
print('boundary half-edges', len(bnd))
nxt = {}
for u, v in bnd: nxt[pid[u]] = (u, v)
loops = []; seen = set()
for p0 in list(nxt):
    if p0 in seen: continue
    L = []; p = p0
    while p not in seen:
        seen.add(p); u, v = nxt[p]; L.append((u, v)); p = pid[v]
        if p not in nxt: break
    loops.append(L)
print('loops', [len(l) for l in loops])
newV = []; newC = []; newF = []; nvtot = len(V)
DEPTH = 0.03; WALLC = np.array([66, 54, 50], np.uint8)
for L in loops:
    ring = np.array([u for u, v in L]); P = V[ring]
    ctr = P.mean(0)
    # plane normal: horizontal outward direction
    nvec = np.array([ctr[0], ctr[1], 0.0]); k = int(np.argmax([NV[kk] @ nvec for kk in range(4)])); n = NV[k]
    inner = P - DEPTH * n
    idx = nvtot + np.arange(len(L)); nvtot += len(L)
    newV.append(inner); newC.append(np.tile(WALLC, (len(L), 1)))
    nl = len(L)
    for i in range(nl):
        u, v = L[i]; up_, vp_ = idx[i], idx[(i + 1) % nl]
        newF += [(v, u, up_), (v, up_, vp_)]
    # cap: polygon traversed in reverse loop order, planar in (t,z)
    t = inner @ RV[k]; z = inner[:, 2]
    pts = np.c_[t, z]; seg = np.array([[i, (i + 1) % nl] for i in range(nl)])
    r = tr.triangulate(dict(vertices=pts, segments=seg), 'p')
    assert len(r['vertices']) == nl, 'steiner points added'
    T = idx[r['triangles']]
    # orient: cap normal must point outward (+n)
    a, b, c_ = V[0] * 0, None, None
    Q = np.vstack(newV[-1:])  # inner ring positions
    p0, p1, p2 = Q[r['triangles'][:, 0]], Q[r['triangles'][:, 1]], Q[r['triangles'][:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0) @ n
    T = np.where((nrm > 0)[:, None], T, T[:, [0, 2, 1]])
    newF += [tuple(x) for x in T]
V = np.vstack([V] + newV); C = np.vstack([C] + newC)
Fn = np.vstack([Fn, np.array(newF, np.int64)])
print('closed', len(loops), 'holes with', len(newF), 'tris')
F = np.vstack([Fn, Fc])
# ---- orientation: component signed volumes (position space)
def comps(F):
    n = pid.max() + 1 if False else None
    A = sp.coo_matrix((np.ones(len(F) * 3), (np.concatenate([F[:, 0], F[:, 1], F[:, 2]]), np.concatenate([F[:, 1], F[:, 2], F[:, 0]]))), shape=(len(V), len(V)))
    return cg.connected_components(A, directed=False)
pk = np.rint(V * 1e6).astype(np.int64); _, pid2 = np.unique(pk, axis=0, return_inverse=True); pid2 = pid2.ravel()
Fp = pid2[F]
A = sp.coo_matrix((np.ones(len(Fp) * 3), (np.concatenate([Fp[:, 0], Fp[:, 1], Fp[:, 2]]), np.concatenate([Fp[:, 1], Fp[:, 2], Fp[:, 0]]))), shape=(pid2.max() + 1, pid2.max() + 1))
nc, lab = cg.connected_components(A, directed=False)
fl = lab[Fp[:, 0]]
P0, P1, P2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
vol = np.einsum('ij,ij->i', P0, np.cross(P1, P2)) / 6
sv = np.bincount(fl, weights=vol, minlength=nc); cntf = np.bincount(fl, minlength=nc)
big = np.nonzero(cntf > 50)[0]
print('components with >50 faces:', len(big), [(int(cntf[i]), round(float(sv[i]), 5)) for i in big[:12]])
flip = np.isin(fl, big[sv[big] < 0])
if flip.any():
    print('flipping', flip.sum(), 'faces'); F[flip] = F[flip][:, [0, 2, 1]]
# ---- boundary / manifold report (position space, whole mesh)
Fp = pid2[F]
e = np.sort(np.concatenate([Fp[:, [0, 1]], Fp[:, [1, 2]], Fp[:, [2, 0]]]), 1)
ue, cnt = np.unique(e, axis=0, return_counts=True)
de = np.concatenate([Fp[:, [0, 1]], Fp[:, [1, 2]], Fp[:, [2, 0]]]); dk = de[:, 0] * (pid2.max() + 1) + de[:, 1]
print('REPORT edges', len(ue), 'boundary', int((cnt == 1).sum()), 'nonmanifold', int((cnt > 2).sum()), 'orientation conflicts', len(dk) - len(np.unique(dk)))
# ---- write
used = np.unique(F); rm = -np.ones(len(V), np.int64); rm[used] = np.arange(len(used)); V = V[used]; C = C[used]; F = rm[F]
R, ce2 = frame(); Xw = (V @ R + ce2).astype(np.float32)
nv, nf = len(Xw), len(F)
hdr = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
       'property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n' % (nv, nf))
vr = np.zeros(nv, np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')]))
vr['x'], vr['y'], vr['z'] = Xw[:, 0], Xw[:, 1], Xw[:, 2]; vr['r'], vr['g'], vr['b'] = C[:, 0], C[:, 1], C[:, 2]
fr = np.zeros(nf, np.dtype([('n', 'u1'), ('i', '<i4', 3)])); fr['n'] = 3; fr['i'] = F.astype(np.int32)
with open(OUT, 'wb') as f:
    f.write(hdr.encode()); f.write(vr.tobytes()); f.write(fr.tobytes())
np.savez(OUT[:-4] + '_local.npz', V=V, C=C, F=F)
print('wrote', OUT, nv, nf, round(time.time() - t0, 1))
