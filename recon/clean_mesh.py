"""Smooth, cleaned tower mesh from the dense cloud(s).

  1. merge dense/fused.ply (+ dense_spire/fused.ply if present)
  2. crop to the tower (cylinder around the axis) and the plaza disk; drop the trees and far background
  3. statistical outlier removal (mean distance to 8 neighbours)
  4. COLMAP poisson_mesher (screened Poisson, depth 12) on the cleaned cloud
  5. drop low-density / out-of-crop vertices and small floating pieces, then light Taubin smoothing
     (shrink-free, keeps edges better than plain Laplacian)
Outputs: dense/fused_clean.ply, dense/meshed-clean.ply
Crop sizes are in model units (orbit radius ~3.2, tower base half-width ~1.1, spire tip h ~5.5-6.2),
measured from the cloud on 2026-12-05.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tower_frame import cyl, read_fused, tower_frame, write_fused  # noqa: E402

COLMAP = r"C:\Colmap\bin\colmap.exe"
DENSE = HERE / "dense"
R_TOWER, R_PLAZA, H_GROUND, H_TOP, H_SPIRE = 1.35, 2.0, -0.10, 6.3, 5.0
TRIM = 5  # Poisson density trim; 7 cut the thinly covered spire and the shaft base behind the balustrade
DEPTH = int(sys.argv[1]) if len(sys.argv) > 1 else 11  # 12: 13 GB RAM, 17.8M verts - more than the depth maps resolve

centre, up, rad = tower_frame()
def build_cloud():
    clouds = [DENSE / "fused.ply"] + [p for p in [HERE / "dense_spire" / "fused.ply"] if p.exists()]
    parts, total = [], 0
    for p in clouds:  # crop in 4M-point slices so the full 33M cloud never sits in RAM as float64
        src = read_fused(p); total += len(src)
        for s in range(0, len(src), 4_000_000):
            c = src[s:s + 4_000_000]
            h, r = cyl(np.stack([c["x"], c["y"], c["z"]], 1).astype(np.float64), centre, up)
            k = ((r < R_TOWER) & (h > H_GROUND - 0.25) & (h < H_TOP)) | \
                ((r < R_PLAZA) & (h <= H_GROUND) & (h > H_GROUND - 0.25))
            parts.append(c[k].copy())
        del src
    v = np.concatenate(parts); del parts
    P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    print(f"{total:,} points from {[str(p.relative_to(HERE)) for p in clouds]}; crop: {len(v):,} kept", flush=True)

    tree = cKDTree(P)
    md = np.empty(len(P), np.float32)
    for s in range(0, len(P), 2_000_000):  # chunked: 9 neighbours x 2 arrays x 25M points would not fit in RAM
        d, _ = tree.query(P[s:s + 2_000_000], k=9, workers=-1)
        md[s:s + 2_000_000] = d[:, 1:].mean(1)
    hp, rp = cyl(P.astype(np.float64), centre, up)
    # the slate spire cone (h > 5.0) has little texture, so its points are sparse and would all fail the
    # neighbour-distance test; keep every point there (first run lost everything above h 5.5 this way)
    ok = (md < md.mean() + 2.0 * md.std()) | ((hp > H_SPIRE) & (rp < 0.6))
    v = v[ok]; del hp, rp
    print(f"outliers: {(~ok).sum():,} removed, {len(v):,} left", flush=True)
    del tree, P
    write_fused(DENSE / "fused_clean.ply", v)
    del v  # free ~0.8 GB before COLMAP Poisson (it needed 13 GB at depth 12)


if os.environ.get("REUSE_CLOUD") and (DENSE / "fused_clean.ply").exists():
    print("reusing dense/fused_clean.ply", flush=True)
else:
    build_cloud()

raw = DENSE / "meshed-clean-raw.ply"
subprocess.run([COLMAP, "poisson_mesher", "--input_path", str(DENSE / "fused_clean.ply"), "--output_path", str(raw),
                "--PoissonMeshing.depth", str(DEPTH), "--PoissonMeshing.trim", str(TRIM),
                "--PoissonMeshing.num_threads", "-1"], check=True, capture_output=True)

# ---- read COLMAP's Poisson PLY: vertex x y z value r g b, face list (int count, int idx)
data = raw.read_bytes()
end = data.index(b"end_header") + len(b"end_header"); end += 2 if data[end:end + 2] == b"\r\n" else 1
hdr = data[:end].decode("ascii").splitlines()
nv = int(next(l for l in hdr if l.startswith("element vertex")).split()[2])
nf = int(next(l for l in hdr if l.startswith("element face")).split()[2])
vprops = [l.split()[1:] for l in hdr if l.startswith("property") and "list" not in l]
vdt = np.dtype([(n, {"float": "<f4", "uchar": "u1", "double": "<f8"}[t]) for t, n in vprops])
V = np.frombuffer(data, vdt, count=nv, offset=end)
F = np.frombuffer(data, "<i4", count=nf * 4, offset=end + nv * vdt.itemsize).reshape(nf, 4)
assert (F[:, 0] == 3).all()
F = F[:, 1:].copy()
X = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float64)
C = np.stack([V["red"], V["green"], V["blue"]], 1)
print(f"poisson: {nv:,} vertices, {nf:,} faces", flush=True)

# ---- drop out-of-crop / low-density vertices, then keep big connected pieces
h, r = cyl(X, centre, up)
dens = V["value"]
vk = ((dens > np.percentile(dens, 1)) | (h > H_SPIRE)) & (((r < R_TOWER) & (h < H_TOP)) | (r < R_PLAZA))
fk = vk[F].all(1)
F = F[fk]
A = sparse.coo_matrix((np.ones(len(F) * 3), (np.repeat(F[:, 0], 3), F[:, [1, 2, 0]].ravel())), shape=(nv, nv))
n_comp, lab = connected_components(A, directed=False)
used = np.zeros(nv, bool); used[F.ravel()] = True
sizes = np.bincount(lab[used], minlength=n_comp)
big = sizes >= max(5000, 0.002 * used.sum())
F = F[big[lab[F[:, 0]]]]
used = np.zeros(nv, bool); used[F.ravel()] = True
remap = -np.ones(nv, np.int64); remap[used] = np.arange(used.sum())
X, C, F = X[used], C[used], remap[F]
print(f"cleaned: {len(X):,} vertices, {len(F):,} faces, {big.sum()} pieces kept", flush=True)

# ---- Taubin smoothing (uniform Laplacian), lambda/mu pair avoids shrinkage
n = len(X)
rows = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
cols = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
W = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
W.data[:] = 1.0
deg = np.asarray(W.sum(1)).ravel(); deg[deg == 0] = 1
L = sparse.diags(1 / deg) @ W
for _ in range(6):
    X = X + 0.5 * (L @ X - X)
    X = X - 0.53 * (L @ X - X)

out = DENSE / "meshed-clean.ply"
vt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
va = np.empty(n, vt); va["x"], va["y"], va["z"] = X.T.astype(np.float32)
va["red"], va["green"], va["blue"] = C.T
fa = np.empty(len(F), np.dtype([("n", "u1"), ("i", "<i4", 3)])); fa["n"] = 3; fa["i"] = F
with open(out, "wb") as fh:
    fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nproperty float y\n"
              f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
              f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode("ascii"))
    fh.write(va.tobytes()); fh.write(fa.tobytes())
print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")
