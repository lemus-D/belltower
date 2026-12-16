"""Drop outside photos that registered weakly: fewer than MIN_OBS triangulated observations.
recon/sparse_ba -> recon/sparse ; writes recon/registered_new.txt (name, observations) for the report."""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLMAP = r"C:\Colmap\bin\colmap.exe"
MIN_OBS = 150
txt = HERE / "sparse_ba_txt"; txt.mkdir(exist_ok=True)
subprocess.run([COLMAP, "model_converter", "--input_path", str(HERE / "sparse_ba"), "--output_path", str(txt),
                "--output_type", "TXT"], check=True, capture_output=True)
new = set((HERE / "new_images.txt").read_text().split())
lines = [l for l in (txt / "images.txt").read_text().splitlines() if l and not l.startswith("#")]
rows, drop = [], []
for head, pts in zip(lines[0::2], lines[1::2]):
    name = head.split()[9]
    if name not in new:
        continue
    obs = sum(1 for v in pts.split()[2::3] if v != "-1")
    rows.append((name, obs))
    if obs < MIN_OBS:
        drop.append(name)
rows.sort(key=lambda r: -r[1])
(HERE / "registered_new.txt").write_text("\n".join(f"{n}\t{o}" for n, o in rows))
(HERE / "dropped_new.txt").write_text("\n".join(drop))
out = HERE / "sparse"; out.mkdir(exist_ok=True)
subprocess.run([COLMAP, "image_deleter", "--input_path", str(HERE / "sparse_ba"), "--output_path", str(out),
                "--image_names_path", str(HERE / "dropped_new.txt")], check=True, capture_output=True)
print(f"new photos registered: {len(rows)}/{len(new)}; kept {len(rows) - len(drop)} (>= {MIN_OBS} observations)")
