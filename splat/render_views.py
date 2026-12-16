"""Run in WSL: render RGB + expected-depth + alpha views of the trained splat from rings of cameras around the
tower, for depth fusion (TSDF) into a clean mesh by Windows-side scripts.

Output: splat/results/tower3/views/
  rgb_XXX.png, depth_XXX.npy (float32, z-depth in splat units, 0 where alpha < 0.5), alpha_XXX.png
  cameras.npz: K (3x3), c2w (N,4,4) OpenCV convention (x right, y down, z forward), W, H,
               norm_to_colmap (4x4: splat/normalised coords -> COLMAP world, the frame of recon/dense/*.ply),
               centre, up, rad (tower axis frame, splat coords), h_lo, h_hi (tower base/tip heights along up)
"""
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
from gsplat import rasterization

sys.path.insert(0, "/root/gsplat/examples")
from datasets.colmap import Parser  # noqa: E402

RES = "/mnt/c/Colmap/belltower_proj/splat/results/tower3"
OUT = f"{RES}/views"; os.makedirs(OUT, exist_ok=True)
W, H = 960, 1440

p = Parser("/mnt/c/Colmap/belltower_proj/splat/data", factor=2, normalize=True, test_every=50)
ck = torch.load(f"{RES}/ckpts/ckpt_29999_rank0.pt", map_location="cuda", weights_only=True)["splats"]
vid = [i for i, n in enumerate(p.image_names) if n.startswith("IMG_")]
c2w_v = p.camtoworlds[vid]; C = c2w_v[:, :3, 3]; ctr = C.mean(0)
up = np.linalg.svd(C - ctr)[2][2]
if up @ c2w_v[:, :3, 1].mean(0) > 0:
    up = -up
d = C - ctr; rad = np.linalg.norm(d - np.outer(d @ up, up), axis=1).mean(); cam_h = (d @ up).mean()
P = p.points - ctr; ph = P @ up; pr = np.linalg.norm(P - np.outer(ph, up), axis=1)
lo, hi = np.percentile(ph[pr < 0.25 * rad], [1, 99.8]); T = hi - lo
a = np.cross(up, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(up, a)
fx = 0.9 * H  # ~77 deg vertical FOV
K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], np.float32)

# rings: (eye radius / orbit radius, eye height above base as fraction of tower height, look-at fraction, n views)
RINGS = [(1.0, (cam_h - lo) / T, 0.25, 40), (1.0, (cam_h - lo) / T + 0.05, 0.55, 40),
         (0.8, 0.45, 0.80, 40), (0.6, 0.70, 0.92, 40), (1.3, 0.30, 0.50, 32)]
poses = []
for rr, eh, th, n in RINGS:
    for k in range(n):
        t = 2 * np.pi * (k + 0.5 * (len(poses) % 2)) / n
        eye = ctr + rr * rad * (np.cos(t) * a + np.sin(t) * b) + (lo + eh * T) * up
        tgt = ctr + (lo + th * T) * up
        z = tgt - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
        M = np.eye(4); M[:3, :3] = np.stack([x, y, z], 1); M[:3, 3] = eye
        poses.append(M)
poses = np.array(poses)

means = ck["means"]; quats = torch.nn.functional.normalize(ck["quats"], dim=-1)
scales = torch.exp(ck["scales"]); opac = torch.sigmoid(ck["opacities"])
colors = torch.cat([ck["sh0"], ck["shN"]], 1)
Kt = torch.tensor(K, device="cuda")[None]
for i, M in enumerate(poses):
    view = torch.tensor(np.linalg.inv(M), dtype=torch.float32, device="cuda")[None]
    with torch.no_grad():
        out, alpha, _ = rasterization(means, quats, scales, opac, colors, view, Kt, W, H, sh_degree=3,
                                      packed=True, rasterize_mode="antialiased", render_mode="RGB+ED")
    rgb = (out[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    dep = out[0, ..., 3].cpu().numpy().astype(np.float32); al = alpha[0, ..., 0].cpu().numpy()
    dep[al < 0.5] = 0
    imageio.imwrite(f"{OUT}/rgb_{i:03d}.png", rgb)
    imageio.imwrite(f"{OUT}/alpha_{i:03d}.png", (al * 255).astype(np.uint8))
    np.save(f"{OUT}/depth_{i:03d}.npy", dep)
np.savez(f"{OUT}/cameras.npz", K=K, c2w=poses, W=W, H=H, norm_to_colmap=np.linalg.inv(p.transform),
         centre=ctr, up=up, rad=rad, h_lo=lo, h_hi=hi)
print(f"wrote {len(poses)} views to {OUT}")
