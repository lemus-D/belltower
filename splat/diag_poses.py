"""Run in WSL: project the SfM points through gsplat's parsed cameras onto a few training images.
If the dots don't sit on the tower, the trainer is reading the poses/intrinsics wrong."""
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "/root/gsplat/examples")
from datasets.colmap import Parser, Dataset  # noqa: E402

p = Parser("/mnt/c/Colmap/belltower_proj/splat/data", factor=2, normalize=True, test_every=100000)
d = Dataset(p, split="train")
out = []
for i in (0, 300, 700, len(d) - 1):
    x = d[i]
    img = x["image"].numpy().astype(np.uint8)
    K = x["K"].numpy(); c2w = x["camtoworld"].numpy(); w2c = np.linalg.inv(c2w)
    P = p.points[np.random.default_rng(0).choice(len(p.points), 40000, replace=False)]
    Xc = P @ w2c[:3, :3].T + w2c[:3, 3]
    Xc = Xc[Xc[:, 2] > 0.05]
    uv = Xc @ K.T; uv = uv[:, :2] / uv[:, 2:3]
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    h, w = img.shape[:2]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    for u, v in uv[ok][::12]:
        dr.ellipse((u - 3, v - 3, u + 3, v + 3), fill=(255, 0, 0))
    im.thumbnail((500, 500)); out.append(im)
    print(i, p.image_names[d.indices[i]], img.shape, "in-frame points", int(ok.sum()), "of", len(uv))
W = sum(o.width for o in out); H = max(o.height for o in out)
sheet = Image.new("RGB", (W, H)); xo = 0
for o in out:
    sheet.paste(o, (xo, 0)); xo += o.width
sheet.save("/mnt/c/Colmap/belltower_proj/splat/diag_poses.jpg", quality=85)
print("saved")
