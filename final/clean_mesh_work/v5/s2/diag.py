"""Watertightness diagnostics of a step-2 ply (clock shells excluded: they are closed, interpenetrating parts by design)."""
import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np, json
from geom import *
import load
import scipy.sparse as sp, scipy.sparse.csgraph as cg
path = sys.argv[1] if len(sys.argv) > 1 else V5 + 'v5_step2.ply'
nn = json.load(open(path + '.meta.json'))['n_noclk']
X, C, F = load.read_ply(path); Y = load.to_local(X).astype(np.float64); F = F.astype(np.int64)
F = F[:nn]
print('non-clock tris', len(F))
tol = 1e-6
key = np.round(Y / tol).astype(np.int64); uk, inv = np.unique(key, axis=0, return_inverse=True); Fw = inv.ravel()[F]
deg = (Fw[:, 0] == Fw[:, 1]) | (Fw[:, 1] == Fw[:, 2]) | (Fw[:, 0] == Fw[:, 2]); Fw = Fw[~deg]
e = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1)
ue, cnt = np.unique(e, axis=0, return_counts=True)
print('edges', len(ue), 'boundary', (cnt == 1).sum(), 'nonmanifold', (cnt > 2).sum())
n = len(uk)
A = sp.coo_matrix((np.ones(len(Fw) * 3), (Fw.ravel(), np.roll(Fw, 1, 1).ravel())), shape=(n, n))
nc, lab = cg.connected_components(A, directed=False); sz = np.bincount(lab)
print('components', int((sz > 0).sum()), np.sort(sz)[::-1][:5])
de = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]).astype(np.int64)
dk = de[:, 0] * n + de[:, 1]; print('duplicate directed edges (orientation conflicts)', len(dk) - len(np.unique(dk)))
b = ue[cnt == 1]; P = uk[b[:, 0]] * tol; z = P[:, 2]
# bucket boundary edges by z band
bands = [(-1, 0.93), (0.93, 1.139), (1.139, 1.15), (1.15, 3.70), (3.70, 3.72), (3.72, 3.95), (3.95, 5)]
for lo, hi in bands: print('  boundary z in [%.3f,%.3f): %d' % (lo, hi, ((z >= lo) & (z < hi)).sum()))
m = (z >= 1.139) & (z < 3.72)
if m.any():
    print('  wall-band boundary edge midpoints (first 12):');
    for p in P[m][:12]: print('   ', np.round(p, 4))
# classify wall-band boundary edges
b2 = b[m]; A = uk[b2[:, 0]] * tol; B = uk[b2[:, 1]] * tol
mid = 0.5 * (A + B)
cheb_x = np.abs(np.abs(mid[:, 0]) - 0.34) < 0.02; cheb_y = np.abs(np.abs(mid[:, 1]) - 0.34) < 0.02
corner = cheb_x & cheb_y
print('wall-band boundary edges at corners:', corner.sum(), ' elsewhere:', (~corner).sum())
rest = ~corner
# near windows? (t within +-0.14 and z at window rows)
for lo, hi in ((1.4, 1.65), (2.05, 2.3), (2.7, 2.93)):
    print('   z', lo, hi, ((mid[:, 2] > lo) & (mid[:, 2] < hi) & rest).sum())
print('   elsewhere not window:', (rest & ~(((mid[:, 2] > 1.4) & (mid[:, 2] < 1.65)) | ((mid[:, 2] > 2.05) & (mid[:, 2] < 2.3)) | ((mid[:, 2] > 2.7) & (mid[:, 2] < 2.93)))).sum())
c_idx = np.nonzero(corner)[0][:6]
for q in c_idx: print('   corner edge', np.round(A[q], 6), np.round(B[q], 6))
# locate non-manifold edges / orientation conflicts
nm = ue[cnt > 2]; print('nonmanifold edge positions:', [np.round(uk[e[0]] * tol, 4).tolist() for e in nm])
vals, c2 = np.unique(dk, return_counts=True); dup = vals[c2 > 1]
print('dup directed edge positions:', [np.round(uk[v // n] * tol, 4).tolist() for v in dup])
