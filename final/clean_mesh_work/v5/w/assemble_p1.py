"""Assemble v5_step1.ply:  v4 shaft/top (z >= 1.0, clipped + bottom snapped to the clean rectangle)  +  modelled arcade/steps (model_col.npz).
Seam is closed by splitting both boundary loops at the union of their vertices (no T-junctions) and forcing identical seam colours."""
import sys, time
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/w'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
import load
from common2 import frame
OUTDIR = 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/'
ZC = 1.14
SNAP_H = 0.12
RECT = dict(px=0.34741, nx=-0.34888, py=0.34987, ny=-0.34631)     # px: +x face coordinate ... (signed coordinates of the 4 face lines)
t0 = time.time()

# ------------------------------------------------------------ v4: clip at z = ZC
Y, C, F = load.load_v4()
Y = Y.astype(np.float64); C = C.astype(np.float64)
z = Y[:, 2]
above = z >= ZC
fa = above[F]
cnt = fa.sum(1)
Fkeep = F[cnt == 3]
cross = F[(cnt == 1) | (cnt == 2)]
print('v4 tris above', len(Fkeep), 'crossing', len(cross), time.time() - t0)
newV = []; newC = []; edge_id = {}


def cut_vertex(a, b):
    k = (min(a, b), max(a, b))
    if k in edge_id: return edge_id[k]
    s = (ZC - z[a]) / (z[b] - z[a])
    p = Y[a] + s * (Y[b] - Y[a]); p[2] = ZC
    c = C[a] + s * (C[b] - C[a])
    idx = len(Y) + len(newV); newV.append(p); newC.append(c); edge_id[k] = idx
    return idx


tris = []
for tri in cross:
    a, b, c = tri
    ab = [above[a], above[b], above[c]]
    if sum(ab) == 1:                      # one vertex above -> one triangle
        i = ab.index(True); v = [a, b, c]; p = v[i]; q = v[(i + 1) % 3]; r = v[(i + 2) % 3]
        tris.append((p, cut_vertex(p, q), cut_vertex(r, p)))
    else:                                 # two above -> quad
        i = ab.index(False); v = [a, b, c]; p = v[i]; q = v[(i + 1) % 3]; r = v[(i + 2) % 3]
        # q, r above ; polygon q r  cut(r,p) cut(p,q)
        c1 = cut_vertex(r, p); c2 = cut_vertex(p, q)
        tris.append((q, r, c1)); tris.append((q, c1, c2))
Y = np.vstack([Y, np.array(newV)]); C = np.vstack([C, np.array(newC)])
F4 = np.vstack([Fkeep, np.array(tris, dtype=np.int64).reshape(-1, 3)]).astype(np.int64)
# drop unreferenced, keep largest connected component
used = np.unique(F4); remap = -np.ones(len(Y), np.int64); remap[used] = np.arange(len(used))
Y = Y[used]; C = C[used]; F4 = remap[F4]
import scipy.sparse as sp, scipy.sparse.csgraph as cg
n = len(Y)
A = sp.coo_matrix((np.ones(len(F4) * 3), (F4.ravel(), np.roll(F4, 1, 1).ravel())), shape=(n, n))
ncomp, lab = cg.connected_components(A, directed=False)
sizes = np.bincount(lab); big = sizes.argmax()
print('components', ncomp, 'sizes top', np.sort(sizes)[::-1][:5])
keepv = lab == big
fk = keepv[F4].all(1)
F4 = F4[fk]
used = np.unique(F4); remap = -np.ones(len(Y), np.int64); remap[used] = np.arange(len(used))
Y = Y[used]; C = C[used]; F4 = remap[F4]
print('v4 kept: verts', len(Y), 'tris', len(F4), time.time() - t0)

# boundary edges at z = ZC
e = np.sort(np.concatenate([F4[:, [0, 1]], F4[:, [1, 2]], F4[:, [2, 0]]]), 1)
ue, ecnt = np.unique(e, axis=0, return_counts=True)
bnd = ue[ecnt == 1]
onplane = (np.abs(Y[bnd[:, 0], 2] - ZC) < 1e-9) & (np.abs(Y[bnd[:, 1], 2] - ZC) < 1e-9)
print('v4 boundary edges', len(bnd), 'on plane', onplane.sum())
seamA = bnd[onplane]
print('other boundary edges (holes etc.) in v4 part:', (~onplane).sum())

# ------------------------------------------------------------ snap bottom band to the rectangle
lines_x = [RECT['px'], RECT['nx']]; lines_y = [RECT['py'], RECT['ny']]
cheb = np.maximum(np.abs(Y[:, 0]), np.abs(Y[:, 1]))
band = (Y[:, 2] < ZC + SNAP_H + 1e-9) & (cheb < 0.45)
w = np.clip(1 - (Y[:, 2] - ZC) / SNAP_H, 0, 1); w = w * w * (3 - 2 * w)
Yn = Y.copy()
moved = 0
for xs in lines_x:
    d = xs - Y[:, 0]
    m = band & (np.abs(d) < 0.012)
    Yn[m, 0] += w[m] * d[m]; moved += m.sum()
for ys in lines_y:
    d = ys - Y[:, 1]
    m = band & (np.abs(d) < 0.012)
    Yn[m, 1] += w[m] * d[m]
print('snapped verts', moved)
Y = Yn
Y = Y.astype(np.float32).astype(np.float64)       # what will be in the ply
sv = np.unique(seamA)
print('seam A verts', len(sv), 'max dev from rect lines:',
      max(np.minimum.reduce([np.abs(Y[sv, 0] - RECT['px']), np.abs(Y[sv, 0] - RECT['nx']), np.abs(Y[sv, 1] - RECT['py']), np.abs(Y[sv, 1] - RECT['ny'])])))
np.savez(OUTDIR + 'w/v4top.npz', Y=Y, C=C, F=F4, seamA=seamA)
print('saved v4top', time.time() - t0)
