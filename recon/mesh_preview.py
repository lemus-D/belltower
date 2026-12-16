"""Preview a vertex-coloured PLY mesh: 4 orthographic views around the tower axis, top row in colour,
bottom row grey with Lambert shading (shows the geometry itself). Vertex splatting with a z-buffer.
    python -P -E recon/mesh_preview.py dense/meshed-clean.ply dense/meshed-clean_preview.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tower_frame import tower_frame  # noqa: E402

src, dst = HERE / sys.argv[1], HERE / sys.argv[2]
SIZE = 1000
data = src.read_bytes()
end = data.index(b"end_header") + len(b"end_header"); end += 2 if data[end:end + 2] == b"\r\n" else 1
hdr = data[:end].decode("ascii").splitlines()
nv = int(next(l for l in hdr if l.startswith("element vertex")).split()[2])
nf = int(next(l for l in hdr if l.startswith("element face")).split()[2])
vt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
V = np.frombuffer(data, vt, count=nv, offset=end)
F = np.frombuffer(data, np.dtype([("n", "u1"), ("i", "<i4", 3)]), count=nf, offset=end + nv * vt.itemsize)["i"]
X = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float32)
C = np.stack([V["r"], V["g"], V["b"]], 1)
# vertex normals = area-weighted face normals, accumulated in chunks
N = np.zeros_like(X)
for s in range(0, len(F), 4_000_000):
    f = F[s:s + 4_000_000]
    fn = np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]])
    for k in range(3):
        np.add.at(N, f[:, k], fn)
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
del F, data

centre, up, rad = tower_frame()
a = np.cross(up, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(up, a)
Q = (X - centre).astype(np.float32); h = Q @ up.astype(np.float32)
rows = [[], []]
for ang in (0, 90, 180, 270):
    t = np.radians(ang); ax = (np.cos(t) * a + np.sin(t) * b).astype(np.float32)
    view = np.cross(up, ax).astype(np.float32)          # camera looks along -view
    u, d = Q @ ax, Q @ view
    lo_u, hi_u = np.percentile(u, [0.2, 99.8]); lo_w, hi_w = h.min(), h.max()
    s = (SIZE - 20) / max(hi_u - lo_u, hi_w - lo_w)
    px = ((u - (lo_u + hi_u) / 2) * s + SIZE / 2).astype(np.int32)
    py = (SIZE / 2 - (h - (lo_w + hi_w) / 2) * s).astype(np.int32)
    ok = (px >= 0) & (px < SIZE) & (py >= 0) & (py < SIZE)
    idx = np.nonzero(ok)[0]; idx = idx[np.argsort(-d[idx])]   # far first, near overwrites
    light = (0.6 * view + 0.5 * up + 0.4 * ax).astype(np.float32); light /= np.linalg.norm(light)
    shade = np.clip(np.abs(N[idx] @ light), 0, 1) * 0.85 + 0.15
    col = np.full((SIZE, SIZE, 3), 255, np.uint8); gry = col.copy()
    col[py[idx], px[idx]] = C[idx]
    gry[py[idx], px[idx]] = (shade[:, None] * np.array([235, 232, 225])).astype(np.uint8)
    rows[0].append(col); rows[1].append(gry)
img = np.concatenate([np.concatenate(r, 1) for r in rows], 0)
Image.fromarray(img).save(dst)
print(f"{nv:,} vertices -> {dst}")
