"""fix1/final_assemble.py - assemble v5_fix1 from the pieces:
   drum_base.npz   v5_step3 body (closed manifold, old clock decals removed) with the smeared arcade brick and the plain drum wall removed, teal vault recoloured
   arc_soup3.npz   arcade running-bond brick tiling (+ curved reveals, roundel rings)
   drum_soup.npz   running-bond brick drum
   clocks_soup.npz four new clock solids (closed manifolds, relief numerals / ticks / hands, 10:10)
 Vertices welded by (position 1e-6 grid, colour); T-junctions repaired; orientation checked; written in the COLMAP frame with the v4 layout."""
import sys, time, json
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s3'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2')
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v3'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work')
import numpy as np
from tjunction import tjunction_repair
GRID = 1e-6
from common2 import frame
import comb
t0 = time.time()
OUT = sys.argv[1] if len(sys.argv) > 1 else 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/bell_tower_mesh_clean_v5_fix1.ply'
b = dict(np.load('drum_base.npz')); Cb = b['C'].astype(np.float64)
# belfry openings: the near-black pockets read as dark brick interiors (like the real belfry, whose openings show a brick back wall in shadow)
zv = b['V'][:, 2]; inb = (zv > 3.9) & (zv < 4.46) & (np.maximum(np.abs(b['V'][:, 0]), np.abs(b['V'][:, 1])) < 0.36)
neutral_dark = inb & (Cb.max(1) < 118) & ((Cb.max(1) - Cb.min(1)) < 24)
Cb[neutral_dark] = np.clip(Cb[neutral_dark] * np.array([1.20, 0.96, 0.90]) + np.array([3, 0, 0]), 0, 255)
print('belfry pocket vertices tinted', neutral_dark.sum())
b['C'] = np.clip(np.rint(Cb), 0, 255).astype(np.uint8)
V, C, F = comb.combine(b, [np.load('arc_soup3.npz'), np.load('drum_soup.npz'), np.load('clocks_soup.npz')])
nb = len(b['F'])
print('combined', len(V), len(F))
# ---- weld by (position, colour)
V = np.round(V / GRID) * GRID
key = np.concatenate([np.rint(V / GRID).astype(np.int64), C.astype(np.int64)], 1)
uk, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
Vn = V[first]; Cn = C[first].astype(np.uint8); Fn = inv[F]
deg = (Fn[:, 0] == Fn[:, 1]) | (Fn[:, 1] == Fn[:, 2]) | (Fn[:, 0] == Fn[:, 2])
Fn = Fn[~deg]; print('welded verts', len(Vn), 'degenerate dropped', deg.sum())
fs = np.sort(Fn, 1); _, ui = np.unique(fs, axis=0, return_index=True)
if len(ui) < len(Fn): print('duplicate faces dropped', len(Fn) - len(ui)); keep = np.zeros(len(Fn), bool); keep[ui] = True; Fn = Fn[keep]
# ---- T-junction repair
Fn, nT = tjunction_repair(Vn, Fn, tol=3e-6)

# ---- sliver clean-up: drop tiny faces that sit on non-manifold edges (position space)
def cleanup(Vn, Fn, passes=6):
    pk = np.rint(Vn / 1e-6).astype(np.int64); _, pid = np.unique(pk, axis=0, return_inverse=True); pid = pid.ravel()
    tot = 0
    for it in range(passes):
        Fp = pid[Fn]
        a = Vn[Fn]; area = 0.5 * np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
        e = np.concatenate([Fp[:, [0, 1]], Fp[:, [1, 2]], Fp[:, [2, 0]]]); fo = np.tile(np.arange(len(Fn)), 3)
        es = np.sort(e, 1); k = es[:, 0] * (pid.max() + 1) + es[:, 1]
        uk, inv, cnt = np.unique(k, return_inverse=True, return_counts=True); inv = inv.ravel()
        bad = np.nonzero(cnt > 2)[0]
        if len(bad) == 0: break
        order = np.argsort(inv, kind='stable'); inv_s = inv[order]; fo_s = fo[order]
        start = np.searchsorted(inv_s, bad); end = np.searchsorted(inv_s, bad, side='right')
        kill = np.zeros(len(Fn), bool)
        for s_, e_ in zip(start, end):
            fs_ = fo_s[s_:e_]; ar_ = area[fs_]; o = np.argsort(ar_)         # smallest first
            for q in o[:len(fs_) - 2]: kill[fs_[q]] = True
        Fn = Fn[~kill]; tot += kill.sum()
        print('  cleanup pass', it, 'non-manifold edges', len(bad), 'faces dropped', kill.sum())
    return Fn
Fn = cleanup(Vn, Fn)
for rnd in range(3):
    Fn, nT2 = tjunction_repair(Vn, Fn, tol=1e-5); Fn = cleanup(Vn, Fn)
# drop zero-area faces
a = Vn[Fn]; area = 0.5 * np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1); Fn = Fn[area > 1e-14]
u = np.unique(Fn); rm = -np.ones(len(Vn), np.int64); rm[u] = np.arange(len(u)); Vn = Vn[u]; Cn = Cn[u]; Fn = rm[Fn]
print('after T-repair', len(Vn), len(Fn), round(time.time() - t0, 1))
np.savez('final_local.npz', V=Vn, C=Cn, F=Fn)
R, ce2 = frame()
Xw = (Vn @ R + ce2).astype(np.float32); nv, nf = len(Xw), len(Fn)
hdr = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
       'property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n' % (nv, nf))
vr = np.zeros(nv, np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')]))
vr['x'], vr['y'], vr['z'] = Xw[:, 0], Xw[:, 1], Xw[:, 2]; vr['r'], vr['g'], vr['b'] = Cn[:, 0], Cn[:, 1], Cn[:, 2]
fr = np.zeros(nf, np.dtype([('n', 'u1'), ('i', '<i4', 3)])); fr['n'] = 3; fr['i'] = Fn.astype(np.int32)
with open(OUT, 'wb') as f: f.write(hdr.encode()); f.write(vr.tobytes()); f.write(fr.tobytes())
print('wrote', OUT, nv, nf, round(time.time() - t0, 1))
