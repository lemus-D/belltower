"""Run in WSL: open the trained bell-tower splat in gsplat's browser viewer (http://localhost:8081),
starting from a good view of the tower with the correct "up" direction.
gsplat's stock simple_viewer starts at an arbitrary camera inside the scene, upside down.
    wsl -d Ubuntu -- /root/gs/bin/python /mnt/c/Colmap/belltower_proj/splat/view_tower.py
"""
import re
import runpy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/gsplat/examples")
from datasets.colmap import Parser  # noqa: E402

RES = "/mnt/c/Colmap/belltower_proj/splat/results/tower3"
CAM = Path(RES) / "viewer_cam.npz"
if not CAM.exists():  # tower axis, orbit radius and height from the video-frame cameras (same as render_orbit.py)
    p = Parser("/mnt/c/Colmap/belltower_proj/splat/data", factor=2, normalize=True, test_every=50)
    vid = [i for i, n in enumerate(p.image_names) if n.startswith("IMG_")]
    c2w = p.camtoworlds[vid]; C = c2w[:, :3, 3]; ctr = C.mean(0)
    up = np.linalg.svd(C - ctr)[2][2]
    if up @ c2w[:, :3, 1].mean(0) > 0:
        up = -up
    d = C - ctr; rad = np.linalg.norm(d - np.outer(d @ up, up), axis=1).mean(); cam_h = (d @ up).mean()
    P = p.points - ctr; ph = P @ up; pr = np.linalg.norm(P - np.outer(ph, up), axis=1)
    lo, hi = np.percentile(ph[pr < 0.25 * rad], [2, 99.5])
    a = np.cross(up, [1.0, 0, 0]); a /= np.linalg.norm(a)
    eye = ctr + 1.4 * rad * a + (cam_h + 0.15 * (hi - lo)) * up
    np.savez(CAM, eye=eye, target=ctr + (lo + 0.45 * (hi - lo)) * up, up=up)
cam = np.load(CAM)

# patch the stock viewer: after the server starts, set the up direction and the initial camera for every client
src = Path("/root/gsplat/examples/simple_viewer.py").read_text()
hook = (
    "    server = viser.ViserServer(port=args.port, verbose=False)\n"
    f"    server.scene.set_up_direction({tuple(map(float, cam['up']))})\n"
    f"    server.initial_camera.position = {tuple(map(float, cam['eye']))}\n"
    f"    server.initial_camera.look_at = {tuple(map(float, cam['target']))}\n"
)
src, n = re.subn(r"    server = viser\.ViserServer\(port=args\.port, verbose=False\)\n", hook, src)
assert n == 1, "viewer patch anchor not found"
out = Path("/root/gsplat/examples/simple_viewer_bt.py"); out.write_text(src)
sys.argv = [str(out), "--ckpt", f"{RES}/ckpts/ckpt_29999_rank0.pt", "--output_dir", RES, "--port", "8081"]
sys.path.insert(0, str(out.parent))
runpy.run_path(str(out), run_name="__main__")
