"""Build the gsplat dataset from the final COLMAP model:
    splat/data/images/      hard links to every registered image (4K frames + outside photos)
    splat/data/images_2/    same stems as .png, each downscaled exactly 2x (gsplat --data_factor 2 pairs files by sorted name)
    splat/data/sparse/0/    cameras.bin images.bin points3D.bin (+ TXT copy for inspection)
    python -P -E splat/prepare_data.py <model_dir>
"""
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
COLMAP = r"C:\Colmap\bin\colmap.exe"
SRC_IMAGES = HERE.parent / "recon" / "images"
model = Path(sys.argv[1]).resolve()
DATA = HERE / "data"
img1, img2, sp = DATA / "images", DATA / "images_2", DATA / "sparse" / "0"
for d in (img1, img2, sp, DATA / "sparse_txt"):
    d.mkdir(parents=True, exist_ok=True)
subprocess.run([COLMAP, "model_converter", "--input_path", str(model), "--output_path", str(sp),
                "--output_type", "BIN"], check=True, capture_output=True)
subprocess.run([COLMAP, "model_converter", "--input_path", str(model), "--output_path", str(DATA / "sparse_txt"),
                "--output_type", "TXT"], check=True, capture_output=True)
lines = [l for l in (DATA / "sparse_txt" / "images.txt").read_text(encoding="utf-8").splitlines()
         if l and not l.startswith("#")]
names = sorted(l.split()[9] for l in lines[0::2])
for stale in set(p.name for p in img1.iterdir()) - set(names):  # model changed since last run
    (img1 / stale).unlink(); (img2 / (Path(stale).stem + ".png")).unlink(missing_ok=True)


def one(n):
    if not (img1 / n).exists():
        os.link(SRC_IMAGES / n, img1 / n)
    out = img2 / (Path(n).stem + ".png")  # PNG: gsplat re-downscales a .jpg images_2 folder itself
    if not out.exists():
        im = Image.open(SRC_IMAGES / n).convert("RGB")
        # width//2, height//2 exactly matches gsplat's cam.width // factor, so intrinsics need no rescale
        im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(out, compress_level=1)


with ThreadPoolExecutor(8) as ex:
    list(ex.map(one, names))
print(f"{len(names)} images -> {DATA}")
