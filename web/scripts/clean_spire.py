"""Clean round-2 downloads (web/raw_spire) like clean_images.py, also dropping near-duplicates of the round-1
photos already in web/clean. Output web/clean_spire/s_*.jpg, web/clean_spire_index.json, web/clean_spire_sheet.jpg
(numbered contact sheet for a visual relevance check)."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "clean_spire"; OUT.mkdir(exist_ok=True)
MIN_SHORT, MAX_LONG = 450, 3200
Image.MAX_IMAGE_PIXELS = 120_000_000


def dhash(im, n=16):
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


old = [dhash(Image.open(f)) for f in sorted((ROOT / "clean").glob("*.jpg"))]
index, kept = [], []
for f in sorted((ROOT / "raw_spire").glob("*")):
    rec = {"src_file": f"raw_spire/{f.name}"}
    try:
        im = Image.open(f)
        if getattr(im, "n_frames", 1) > 1: raise ValueError("animated")
        exif = im.getexif()
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:
        rec["drop"] = f"decode: {e}"[:80]; index.append(rec); continue
    w, h = im.size
    if min(w, h) < MIN_SHORT:
        rec["drop"] = f"small {w}x{h}"; index.append(rec); continue
    d = dhash(im)
    if any((o != d).mean() < 0.08 for o in old):
        rec["drop"] = "duplicate of round 1"; index.append(rec); continue
    if any((k[1] != d).mean() < 0.08 for k in kept):
        rec["drop"] = "duplicate"; index.append(rec); continue
    s = min(1.0, MAX_LONG / max(w, h))
    if s < 1: im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    name = f"s_{f.stem}.jpg"
    keep = Image.Exif()
    for tag in (0x010F, 0x0110):
        if tag in exif: keep[tag] = exif[tag]
    sub = exif.get_ifd(0x8769)
    for tag in (0x920A, 0xA405):
        if tag in sub: keep.get_ifd(0x8769)[tag] = sub[tag]
    im.save(OUT / name, "JPEG", quality=95, exif=keep.tobytes())
    rec.update(file=name, size=list(im.size)); index.append(rec); kept.append((name, d))
(ROOT / "clean_spire_index.json").write_text(json.dumps(index, indent=1))
print(f"{len(index)} downloaded -> {len(kept)} kept")

# contact sheet, 10 per row, 200 px tiles, labelled with the spire_NNN number
T, COLS = 200, 10
rows = (len(kept) + COLS - 1) // COLS
sheet = Image.new("RGB", (COLS * T, rows * T), "white")
dr = ImageDraw.Draw(sheet)
for i, (name, _) in enumerate(kept):
    im = Image.open(OUT / name); im.thumbnail((T - 4, T - 18))
    x, y = (i % COLS) * T, (i // COLS) * T
    sheet.paste(im, (x + 2, y + 16)); dr.text((x + 4, y + 2), name[8:11], fill="red")
sheet.save(ROOT / "clean_spire_sheet.jpg", quality=85)
