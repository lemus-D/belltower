import sys
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, load
import scipy.sparse as sp, scipy.sparse.csgraph as cg
path = sys.argv[1] if len(sys.argv) > 1 else 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/v5_step1.ply'
X, C, F = load.read_ply(path)
Y = load.to_local(X).astype(np.float64)
print('verts', len(Y), 'tris', len(F))
for tol in (1e-6, 1e-5):
    key = np.round(Y / tol).astype(np.int64); uk, inv = np.unique(key, axis=0, return_inverse=True); Fw = inv.ravel()[F]
    deg = (Fw[:, 0] == Fw[:, 1]) | (Fw[:, 1] == Fw[:, 2]) | (Fw[:, 0] == Fw[:, 2])
    Fw = Fw[~deg]
    e = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    print('tol', tol, 'welded verts', len(uk), 'degenerate', deg.sum(), 'edges', len(ue), 'boundary', (cnt == 1).sum(), 'nonmanifold', (cnt > 2).sum())
    n = len(uk)
    A = sp.coo_matrix((np.ones(len(Fw) * 3), (Fw.ravel(), np.roll(Fw, 1, 1).ravel())), shape=(n, n))
    nc, lab = cg.connected_components(A, directed=False)
    sz = np.bincount(lab)
    print('  components', nc, np.sort(sz)[::-1][:4])
    bnd = ue[cnt == 1]
    P = uk[bnd[:, 0]] * tol
    # boundary edges by region
    z = P[:, 2]; ch = np.maximum(np.abs(P[:, 0]), np.abs(P[:, 1]))
    print('  boundary z range', z.min() if len(z) else None, z.max() if len(z) else None, ' in z<1.0:', (z < 1.0).sum(), ' z>=1.0:', (z >= 1.0).sum())
    # orientation consistency: directed edges duplicates
    de = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]).astype(np.int64)
    dk = de[:, 0] * n + de[:, 1]
    print('  duplicate directed edges', len(dk) - len(np.unique(dk)))
a = Y[F]; ar = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2
print('tiny tris <1e-9:', (ar < 1e-9).sum(), ' <1e-10:', (ar < 1e-10).sum())
