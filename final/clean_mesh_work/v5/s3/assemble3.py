"""Step 3, stage C: assemble v5_step3_raw.ply
   = v5_step2 below the shaft seam (wall, arcade, steps, clocks)   [UP part of step 2 = old scanned belfry/rail/cap/old urns REMOVED]
   + new clean belfry (belfry_col.npz)                              [welded at the shaft top seam z=3.715 and at the drum ring z=4.545]
   + the modelled cupola from step 2 (drum .. finial), stone recoloured to the common limestone tone.
Vertices are welded by (position 1e-7, colour); T-junctions between parts are repaired; output in the COLMAP frame."""
import sys, time, json
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s3'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2')
import numpy as np
from scipy.spatial import cKDTree
from geom import *
import load
from common2 import frame
t0 = time.time()
OUT = sys.argv[1] if len(sys.argv) > 1 else V5 + 's3/v5_step3_raw.ply'
Z0 = 4.545; ZTS = 3.715
STONE_T = np.array([193., 184., 170.])
X, Cin, Fin = load.read_ply(V5 + 'v5_step2.ply'); Y = load.to_local(X).astype(np.float64); Cin = Cin.astype(np.float64); Fin = Fin.astype(np.int64)
nclk = json.load(open(V5 + 'v5_step2.ply.meta.json'))['n_noclk']
isclk = np.arange(len(Fin)) >= nclk
zf = Y[Fin][:, :, 2]; zc = zf.mean(1)
up = (~isclk) & (zc > ZTS - 1e-4)
low = ~up
# cupola = part of UP strictly above the cap plane, minus cap and old urns
cen = Y[Fin].mean(1)
allabove = (zf.min(1) > Z0 - 1e-5)
cap = (np.abs(zf - Z0) < 1e-5).all(1)
near_urn = (np.abs(np.abs(cen[:, 0]) - 0.275) < 0.045) & (np.abs(np.abs(cen[:, 1]) - 0.275) < 0.045) & (cen[:, 2] < 4.70)
cup = up & allabove & ~cap & ~near_urn
print('low', low.sum(), 'up (dropped)', (up & ~cup).sum(), 'cupola', cup.sum())
Flow = Fin[low]; Fcup = Fin[cup]
# ---------------- shaft top seam: snap the loop vertices (z=ZT) exactly onto the rectangle
pr = np.load(S2 + 'prep.npz')
hx1, hy1 = pr['us_P0'][0][0], pr['us_P0'][0][1]; hx0 = pr['us_P0'][-1][0]; hy0 = pr['us_P2'][0][1]
Y = Y.copy()
on = np.abs(Y[:, 2] - ZTS) < 2e-5
cand = on & ((np.abs(Y[:, 0] - hx0) < 2e-5) | (np.abs(Y[:, 0] - hx1) < 2e-5) | (np.abs(Y[:, 1] - hy0) < 2e-5) | (np.abs(Y[:, 1] - hy1) < 2e-5))
used_low = np.zeros(len(Y), bool); used_low[Flow.ravel()] = True
sn = cand & used_low
for ax, val in ((0, hx0), (0, hx1), (1, hy0), (1, hy1)):
    m = sn & (np.abs(Y[:, ax] - val) < 2e-5); Y[m, ax] = val
Y[sn, 2] = ZTS
print('seam verts snapped', sn.sum())
# ---------------- cupola ring snap to the belfry's drum ring
bp = np.load('belfry_col.npz'); BP = bp['P'].reshape(-1, 3); BC = bp['C'].reshape(-1, 3); BF = np.arange(len(BP)).reshape(-1, 3)
ring_b = np.unique(np.round(BP[(np.abs(BP[:, 2] - Z0) < 1e-7) & (np.hypot(BP[:, 0], BP[:, 1]) < 0.2225)], 10), axis=0)
used_cup = np.zeros(len(Y), bool); used_cup[Fcup.ravel()] = True
ring_c = np.nonzero(used_cup & (np.abs(Y[:, 2] - Z0) < 1e-5) & (np.abs(np.hypot(Y[:, 0], Y[:, 1]) - 0.222) < 1e-3))[0]
print('drum ring: belfry', len(ring_b), 'cupola', len(ring_c))
tr = cKDTree(ring_b); dd, ii = tr.query(Y[ring_c]); print('  ring snap distance max', dd.max())
assert dd.max() < 2e-5, 'ring mismatch'
Y[ring_c] = ring_b[ii]
# ---------------- harmonise cupola stone colour with the belfry/arcade limestone
Cc = Cin.copy()
cv = np.zeros(len(Y), bool); cv[Fcup.ravel()] = True
STONEC = np.array([162., 148., 128.])
band = cv & (Y[:, 2] > Z0 + 0.1385) & (Y[:, 2] < Z0 + 0.795) & ((Cin[:, 0] - Cin[:, 2]) < 50)
Cc[band] = np.clip(Cin[band] * (STONE_T / STONEC), 0, 255)
print('cupola stone vertices recoloured', band.sum())
# drum brick colour: take the cupola's own drum colour as the belfry drum base
drum_v = cv & (np.abs(Y[:, 2] - Z0) < 1e-5)
drum_col = np.median(Cin[drum_v], axis=0); print('cupola drum ring colour', drum_col)
# ---------------- put everything in one soup and weld
def sel_part(F, Yv, Cv):
    u = np.unique(F); rm = -np.ones(len(Yv), np.int64); rm[u] = np.arange(len(u)); return Yv[u], Cv[u], rm[F]
Vl, Cl, Fl = sel_part(Flow, Y, Cc)
Vc, Cu, Fcp = sel_part(Fcup, Y, Cc)
# belfry drum bricks: re-tint to the cupola drum colour (they came out of the generic palette)
bdrum = (BC[:, 0] - BC[:, 2] > 60)
BC = BC.copy(); BC[bdrum] = BC[bdrum] * (drum_col / np.array([158., 92., 78.]))
V = np.vstack([Vl, Vc, BP]); Col = np.vstack([Cl, Cu, BC])
F = np.vstack([Fl, Fcp + len(Vl), BF + len(Vl) + len(Vc)])
isc = np.zeros(len(F), bool); isc[:len(Fl)] = False
n_noclk_low = int((~isclk[low]).sum())
# faces of the clocks are the tail of Flow; keep their index range for the diag
clk_flag = np.concatenate([isclk[low], np.zeros(len(Fcp) + len(BF), bool)])
Cu8 = np.clip(np.rint(Col), 0, 255).astype(np.int64)
V = np.round(V / 1e-6) * 1e-6          # common 1e-6 grid (~9 micron at real scale): removes sub-micron slivers/near-duplicate vertices
key = np.concatenate([np.rint(V * 1e6).astype(np.int64), Cu8], 1)
uk, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
Vn = V[first]; Cn = Cu8[first].astype(np.uint8); Fn = inv[F]
deg = (Fn[:, 0] == Fn[:, 1]) | (Fn[:, 1] == Fn[:, 2]) | (Fn[:, 0] == Fn[:, 2])
print('welded verts', len(Vn), 'degenerate dropped', deg.sum(), time.time() - t0)
Fn = Fn[~deg]; clk_flag = clk_flag[~deg]
# dedupe identical faces
fs = np.sort(Fn, 1); _, ui = np.unique(fs, axis=0, return_index=True)
if len(ui) < len(Fn): print('duplicate faces dropped', len(Fn) - len(ui)); keepf = np.zeros(len(Fn), bool); keepf[ui] = True; Fn = Fn[keepf]; clk_flag = clk_flag[keepf]

exec(open('tjunction.py').read())
Fnc = Fn[~clk_flag]; Fcl = Fn[clk_flag]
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
np.savez(OUT[:-4] + '_local.npz', V=Vn, C=Cn, F=Fn, n_noclk=n_noclk)
print('wrote', OUT, nv, nf, round(time.time() - t0, 1))
