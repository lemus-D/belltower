"""Run in WSL: render a clean 360-degree orbit of the trained splat around the tower axis (the default gsplat
trajectory interpolates between all photo poses and swings through trees / the ground).
Axis, orbit radius and height come from the video-frame cameras (they circle the tower).
Writes splat/results/tower3/orbit/orbit.mp4 and a few still frames."""
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
from gsplat import rasterization

sys.path.insert(0, "/root/gsplat/examples")
from datasets.colmap import Parser  # noqa: E402

RES = "/mnt/c/Colmap/belltower_proj/splat/results/tower3"
OUT = f"{RES}/orbit"; os.makedirs(OUT, exist_ok=True)
N_FRAMES, W, H = int(os.environ.get("FRAMES", 240)), 1080, 1920

p = Parser("/mnt/c/Colmap/belltower_proj/splat/data", factor=2, normalize=True, test_every=50)
ck = torch.load(f"{RES}/ckpts/ckpt_29999_rank0.pt", map_location="cuda", weights_only=True)["splats"]

vid = [i for i, n in enumerate(p.image_names) if n.startswith("IMG_")]
c2w = p.camtoworlds[vid]; C = c2w[:, :3, 3]; ctr = C.mean(0)
up = np.linalg.svd(C - ctr)[2][2]
if up @ c2w[:, :3, 1].mean(0) > 0:  # OpenCV camera y points down
    up = -up
d = C - ctr; rad = np.linalg.norm(d - np.outer(d @ up, up), axis=1).mean()
cam_h = (d @ up).mean()
P = p.points - ctr; ph = P @ up; pr = np.linalg.norm(P - np.outer(ph, up), axis=1)
inner = pr < 0.25 * rad
lo, hi = np.percentile(ph[inner], [2, 99.5])            # tower base .. spire tip along the axis
target_h = lo + 0.42 * (hi - lo)
fx = p.Ks_dict[p.camera_ids[vid[0]]][0, 0] * 0.85        # a touch wider than the phone frames
K = torch.tensor([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
a = np.cross(up, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(up, a)

means = ck["means"]; quats = torch.nn.functional.normalize(ck["quats"], dim=-1)
scales = torch.exp(ck["scales"]); opac = torch.sigmoid(ck["opacities"])
colors = torch.cat([ck["sh0"], ck["shN"]], 1)
writer = imageio.get_writer(f"{OUT}/orbit.mp4", fps=30, quality=8, macro_block_size=8)
for k in range(N_FRAMES):
    t = 2 * np.pi * k / N_FRAMES
    eye = ctr + 1.15 * rad * (np.cos(t) * a + np.sin(t) * b) + (cam_h + 0.10 * (hi - lo)) * up
    tgt = ctr + target_h * up
    z = tgt - eye; z /= np.linalg.norm(z)                 # OpenCV: +z forward, +y down, +x right
    x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z], 1); M = np.eye(4); M[:3, :3] = R; M[:3, 3] = eye
    view = torch.tensor(np.linalg.inv(M), dtype=torch.float32, device="cuda")[None]
    with torch.no_grad():
        img, _, _ = rasterization(means, quats, scales, opac, colors, view, K, W, H, sh_degree=3,
                                  packed=True, rasterize_mode="antialiased", render_mode="RGB")
    frame = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    writer.append_data(frame)
    if k % (N_FRAMES // 6) == 0:
        imageio.imwrite(f"{OUT}/frame_{k:03d}.jpg", frame, quality=92)
writer.close()
print("wrote", OUT)
