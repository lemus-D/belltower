"""Run in WSL: render RGB + expected-depth + alpha of the trained splat from the REAL photo poses (where the splat is
most trustworthy), for depth fusion. Complements render_views.py (synthetic rings, some of which look foggy because
no photos were taken from there).

Output: splat/results/tower3/views_train/
  rgb_XXXX.png, alpha_XXXX.png, depth_XXXX.npy (float32 z-depth, splat units, 0 where alpha < 0.5)
  cameras.npz: names, K (N,3,3), c2w (N,4,4) OpenCV convention, W (N,), H (N,), norm_to_colmap, centre, up, rad,
               h_lo, h_hi  (same meaning as views/cameras.npz)
Uses every 2nd video frame (439) + all outside photos (52), undistorted pinhole intrinsics at data_factor 2.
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
OUT = f"{RES}/views_train"; os.makedirs(OUT, exist_ok=True)
p = Parser("/mnt/c/Colmap/belltower_proj/splat/data", factor=2, normalize=True, test_every=50)
ck = torch.load(f"{RES}/ckpts/ckpt_29999_rank0.pt", map_location="cuda", weights_only=True)["splats"]
vid = [i for i, n in enumerate(p.image_names) if n.startswith("IMG_")]
c2w_v = p.camtoworlds[vid]; C = c2w_v[:, :3, 3]; ctr = C.mean(0)
up = np.linalg.svd(C - ctr)[2][2]
if up @ c2w_v[:, :3, 1].mean(0) > 0:
    up = -up
d = C - ctr; rad = np.linalg.norm(d - np.outer(d @ up, up), axis=1).mean()
P = p.points - ctr; ph = P @ up; pr = np.linalg.norm(P - np.outer(ph, up), axis=1)
lo, hi = np.percentile(ph[pr < 0.25 * rad], [1, 99.8])

sel = vid[::2] + [i for i, n in enumerate(p.image_names) if not n.startswith("IMG_")]
means = ck["means"]; quats = torch.nn.functional.normalize(ck["quats"], dim=-1)
scales = torch.exp(ck["scales"]); opac = torch.sigmoid(ck["opacities"])
colors = torch.cat([ck["sh0"], ck["shN"]], 1)
Ks, c2ws, Ws, Hs, names = [], [], [], [], []
for j, i in enumerate(sel):
    cid = p.camera_ids[i]
    K = p.Ks_dict[cid].astype(np.float32); W, H = p.imsize_dict[cid]
    if cid in p.roi_undist_dict:  # parser undistorts + crops; match that crop
        x0, y0, W, H = p.roi_undist_dict[cid]; K = K.copy(); K[0, 2] -= x0; K[1, 2] -= y0
    c2w = p.camtoworlds[i]
    view = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda")[None]
    with torch.no_grad():
        out, alpha, _ = rasterization(means, quats, scales, opac, colors, view,
                                      torch.tensor(K, device="cuda")[None], int(W), int(H), sh_degree=3,
                                      packed=True, rasterize_mode="antialiased", render_mode="RGB+ED")
    rgb = (out[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    dep = out[0, ..., 3].cpu().numpy().astype(np.float32); al = alpha[0, ..., 0].cpu().numpy()
    dep[al < 0.5] = 0
    imageio.imwrite(f"{OUT}/rgb_{j:04d}.png", rgb)
    imageio.imwrite(f"{OUT}/alpha_{j:04d}.png", (al * 255).astype(np.uint8))
    np.save(f"{OUT}/depth_{j:04d}.npy", dep)
    Ks.append(K); c2ws.append(c2w); Ws.append(W); Hs.append(H); names.append(p.image_names[i])
np.savez(f"{OUT}/cameras.npz", names=np.array(names), K=np.array(Ks), c2w=np.array(c2ws), W=np.array(Ws),
         H=np.array(Hs), norm_to_colmap=np.linalg.inv(p.transform), centre=ctr, up=up, rad=rad, h_lo=lo, h_hi=hi)
print(f"wrote {len(sel)} views to {OUT}")
