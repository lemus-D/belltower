"""Stage 3: assemble v5_step2.ply = LOW (step-1 arcade/steps/stub) + clean brick wall + UP (v4 balustrade/belfry/top) + 4 clock parts.
Vertices are welded by (position 1e-7, colour); T-junctions between the non-clock parts are repaired; output is in the COLMAP frame."""
import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np, time, json
from scipy.spatial import cKDTree
from geom import *
import load
from common2 import frame
t0 = time.time()
OUT = sys.argv[1] if len(sys.argv) > 1 else V5 + 'v5_step2.ply'
pr = np.load(S2 + 'prep.npz'); wl = np.load(S2 + 'wall.npz')
Y = pr['Y']; C = pr['C']; FL = pr['FL']; FU = pr['FU']
Fold = np.vstack([FL, FU])
used = np.unique(Fold); remap = -np.ones(len(Y), np.int64); remap[used] = np.arange(len(used))
Yo = Y[used]; Co = C[used]; Fo = remap[Fold]
Pw = wl['P'].reshape(-1, 3); Cw = wl['C'].reshape(-1, 3); Fw = np.arange(len(Pw)).reshape(-1, 3)
Xc, Cc_, Fc = load.read_ply(V5 + 'part_clocks_local.ply'); Xc = Xc.astype(np.float64); Cc_ = Cc_.astype(np.float64); Fc = Fc.astype(np.int64)
print('lower+upper', len(Fo), 'wall', len(Fw), 'clocks', len(Fc))
V = np.vstack([Yo, Pw, Xc]); Col = np.vstack([Co, Cw, Cc_])
F = np.vstack([Fo, Fw + len(Yo), Fc + len(Yo) + len(Pw)])
n_pre = len(Fo) + len(Fw)
Cu = np.clip(np.rint(Col), 0, 255).astype(np.int64)
key = np.concatenate([np.rint(V * 1e7).astype(np.int64), Cu], 1)
uk, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
inv = inv.ravel()
Vn = V[first]; Cn = Cu[first].astype(np.uint8); Fn = inv[F]
deg = (Fn[:, 0] == Fn[:, 1]) | (Fn[:, 1] == Fn[:, 2]) | (Fn[:, 0] == Fn[:, 2])
print('welded verts', len(Vn), 'degenerate tris dropped', deg.sum())
Fnc = Fn[:n_pre][~deg[:n_pre]]; Fcl = Fn[n_pre:][~deg[n_pre:]]


def tjunction_repair(V, F, passes=8):
    """boundary vertices lying on the interior of another boundary edge split that edge (and its triangle)."""
    tot = 0
    for it in range(passes):
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); fi = np.tile(np.arange(len(F)), 3)
        # boundary in POSITION space (vertices duplicated by colour must not count as boundary)
        pk = np.rint(V * 1e7).astype(np.int64); _, pid = np.unique(pk, axis=0, return_inverse=True); pid = pid.ravel()
        k = np.sort(pid[e], 1); ue, inv_, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True); inv_ = inv_.ravel()
        bm = cnt[inv_] == 1
        be = e[bm]; bf = fi[bm]
        # one representative vertex per boundary position
        bpos = np.unique(be); bpid = pid[bpos]; _, fr_ = np.unique(bpid, return_index=True); bv = bpos[fr_]
        if len(be) == 0: break
        tree = cKDTree(V[bv]); L = np.linalg.norm(V[be[:, 1]] - V[be[:, 0]], axis=1); mid = 0.5 * (V[be[:, 0]] + V[be[:, 1]])
        cand = tree.query_ball_point(mid, L / 2 + 1e-7)
        splits = {}
        for q, c in enumerate(cand):
            u, v = be[q]; d = V[v] - V[u]; l2 = d @ d; pts = []
            for wi in c:
                w = bv[wi]
                if pid[w] == pid[u] or pid[w] == pid[v]: continue
                s_ = (V[w] - V[u]) @ d / l2
                if s_ <= 1e-6 or s_ >= 1 - 1e-6: continue
                if np.linalg.norm(V[u] + s_ * d - V[w]) < 2e-7: pts.append((s_, w))
            if pts: splits[q] = [w for _, w in sorted(pts)]
        if not splits: break
        kill = np.zeros(len(F), bool); new = []; n_done = 0
        for q, ws_ in splits.items():
            f = bf[q]
            if kill[f]: continue
            u, v = be[q]; tri = F[f]
            i = [a for a in range(3) if tri[a] == u and tri[(a + 1) % 3] == v][0]
            x = tri[(i + 2) % 3]; chain = [u] + ws_ + [v]
            for a in range(len(chain) - 1): new.append((chain[a], chain[a + 1], x))
            kill[f] = True; n_done += 1
        F = np.vstack([F[~kill], np.array(new, dtype=np.int64)]); tot += n_done
        print('  T-repair pass', it, 'edges split', n_done, 'of', len(splits))
    return F, tot
Fnc, nT = tjunction_repair(Vn, Fnc)
Fn = np.vstack([Fnc, Fcl]); n_noclk = len(Fnc)
u = np.unique(Fn); rm = -np.ones(len(Vn), np.int64); rm[u] = np.arange(len(u)); Vn = Vn[u]; Cn = Cn[u]; Fn = rm[Fn]
R, ce2 = frame()
Xw = (Vn @ R + ce2).astype(np.float32)
nv, nf = len(Xw), len(Fn)
hdr = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
       'property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n' % (nv, nf))
vr = np.zeros(nv, np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')]))
vr['x'], vr['y'], vr['z'] = Xw[:, 0], Xw[:, 1], Xw[:, 2]; vr['r'], vr['g'], vr['b'] = Cn[:, 0], Cn[:, 1], Cn[:, 2]
fr = np.zeros(nf, np.dtype([('n', 'u1'), ('i', '<i4', 3)])); fr['n'] = 3; fr['i'] = Fn.astype(np.int32)
with open(OUT, 'wb') as f:
    f.write(hdr.encode()); f.write(vr.tobytes()); f.write(fr.tobytes())
json.dump({'n_noclk': n_noclk}, open(OUT + '.meta.json', 'w'))
print('wrote', OUT, nv, nf, round(time.time() - t0, 1))
