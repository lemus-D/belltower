"""Decode every downloaded image (web/raw, web/raw_web), apply EXIF orientation, convert to RGB JPEG,
cap the long side at 3200 px, drop tiny / animated / near-duplicate images, keep the EXIF focal length.
Output: web/clean/<name>.jpg and web/clean_index.json.
    python -I web/scripts/clean_images.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "clean"; OUT.mkdir(exist_ok=True)
MIN_SHORT, MAX_LONG = 450, 3200
Image.MAX_IMAGE_PIXELS = 120_000_000


def dhash(im, n=16):
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


index, hashes, index_ref = [], [], []
files = sorted((ROOT / "raw").glob("*")) + sorted((ROOT / "raw_web").glob("*"))
for f in files:
    rec = {"src_file": f"{f.parent.name}/{f.name}"}
    try:
        im = Image.open(f)
        if getattr(im, "n_frames", 1) > 1:
            raise ValueError("animated")
        exif = im.getexif()
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:  # not an image / unsupported
        rec["drop"] = f"decode: {e}"[:80]; index.append(rec); continue
    w, h = im.size
    if min(w, h) < MIN_SHORT:
        rec["drop"] = f"small {w}x{h}"; index.append(rec); continue
    d = dhash(im)
    dup = next((j for j, (hh, _) in enumerate(hashes) if (hh != d).mean() < 0.08), None)
    if dup is not None:
        # keep the larger of the two
        if w * h <= hashes[dup][1][0] * hashes[dup][1][1]:
            rec["drop"] = f"duplicate of {index_ref[dup]}"; index.append(rec); continue
    s = min(1.0, MAX_LONG / max(w, h))
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    name = f"{f.parent.name.replace('raw_web', 'w').replace('raw', 'o')}_{f.stem}.jpg"
    keep = Image.Exif()
    for tag in (0x010F, 0x0110):  # Make, Model
        if tag in exif: keep[tag] = exif[tag]
    sub = exif.get_ifd(0x8769)
    for tag in (0x920A, 0xA405):  # FocalLength, FocalLengthIn35mmFilm
        if tag in sub: keep.get_ifd(0x8769)[tag] = sub[tag]
    im.save(OUT / name, "JPEG", quality=95, exif=keep.tobytes())
    rec.update(file=name, size=list(im.size))
    if dup is not None:  # replace the smaller duplicate kept earlier
        old = index_ref[dup]
        (OUT / old).unlink(missing_ok=True)
        for r in index:
            if r.get("file") == old: r["drop"] = f"duplicate of {name}"; r.pop("file")
        hashes[dup] = (d, im.size); index_ref[dup] = name
    else:
        hashes.append((d, im.size))
        index_ref.append(name)
    index.append(rec)

(ROOT / "clean_index.json").write_text(json.dumps(index, indent=1))
kept = [r for r in index if r.get("file")]
print(f"{len(files)} downloaded -> {len(kept)} kept")
from collections import Counter
print(Counter(r["drop"].split(" ")[0].rstrip(":") for r in index if "drop" in r))
