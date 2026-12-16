"""Run inside WSL: check gsplat's COLMAP parser reads splat/data (COLMAP 4.2 binary model, PNG images_2)."""
import sys
sys.path.insert(0, "/root/gsplat/examples")
from datasets.colmap import Parser, Dataset  # noqa: E402

p = Parser("/mnt/c/Colmap/belltower_proj/splat/data", factor=2, normalize=True, test_every=100000)
print("images", len(p.image_names), "cameras", len(p.Ks_dict), "points", len(p.points))
print("first", p.image_names[0], p.image_paths[0], p.imsize_dict[p.camera_ids[0]])
d = Dataset(p, split="train")
x = d[0]
print("sample", x["image"].shape, x["K"])
print("scene scale", p.scene_scale if hasattr(p, "scene_scale") else "?")
