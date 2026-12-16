"""Quick look at the dense cloud: 4 orthographic views of a random subsample of dense/fused.ply -> dense/preview.png.
Up axis is taken as the normal of the plane best fitting the video camera centres (the orbit)."""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DENSE = HERE / "dense"
N_SAMPLE, SIZE = 4_000_000, 900

data = (DENSE / "fused.ply").read_bytes()
end = data.index(b"end_header") + len(b"end_header"); end += 2 if data[end:end + 2] == b"\r\n" else 1
dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
               ("r", "u1"), ("g", "u1"), ("b", "u1")])
v = np.frombuffer(data, dt, offset=end)
idx = np.random.default_rng(0).choice(len(v), min(N_SAMPLE, len(v)), replace=False)
v = v[idx]
P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
RGB = np.stack([v["r"], v["g"], v["b"]], 1)

# camera centres of the video frames -> orbit plane -> up vector
C, even = [], True
for line in open(DENSE / "sparse_txt" / "images.txt", encoding="utf-8"):
    if line.startswith("#"):
        continue
    if even:
        f = line.split()
        if f[9].startswith("IMG_"):
            qw, qx, qy, qz, tx, ty, tz = map(float, f[1:8])
            R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                          [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                          [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
            C.append((-R.T @ np.array([tx, ty, tz]), R[1]))  # R[1] = camera "down" (y) axis in world
    even = not even
cen = np.array([c for c, _ in C]); down = np.array([d for _, d in C]).mean(0)
up = np.linalg.svd(cen - cen.mean(0))[2][2]
if up @ down > 0:
    up = -up
centre = cen.mean(0)

# keep points near the tower (within 1.5x orbit radius horizontally) to drop far background
rad = np.linalg.norm((cen - centre) - np.outer((cen - centre) @ up, up), axis=1).mean()
Q = P - centre
h = Q @ up
horiz = Q - np.outer(h, up)
keep = np.linalg.norm(horiz, axis=1) < 1.5 * rad
Q, h, RGB = Q[keep], h[keep], RGB[keep]
a = np.linalg.svd(np.cross(up, np.eye(3)))[2][0]; a -= (a @ up) * up; a /= np.linalg.norm(a)
b = np.cross(up, a)

views = []
for ang in (0, 90, 180, 270):
    t = np.radians(ang)
    ax = np.cos(t) * a + np.sin(t) * b
    depth_ax = np.cross(up, ax)
    u, w, d = Q @ ax, h, Q @ depth_ax
    lo_u, hi_u = np.percentile(u, [0.5, 99.5]); lo_w, hi_w = np.percentile(w, [0.2, 100])
    s = (SIZE - 20) / max(hi_u - lo_u, hi_w - lo_w)
    px = ((u - (lo_u + hi_u) / 2) * s + SIZE / 2).astype(int)
    py = (SIZE / 2 - (w - (lo_w + hi_w) / 2) * s).astype(int)
    ok = (px >= 0) & (px < SIZE) & (py >= 0) & (py < SIZE)
    order = np.argsort(-d[ok])  # far first, near overwrites
    img = np.full((SIZE, SIZE, 3), 255, np.uint8)
    img[py[ok][order], px[ok][order]] = RGB[ok][order]
    views.append(img)
Image.fromarray(np.concatenate(views, 1)).save(DENSE / "preview.png")
print(f"{len(v):,} sampled, {keep.sum():,} near tower -> {DENSE / 'preview.png'}")
