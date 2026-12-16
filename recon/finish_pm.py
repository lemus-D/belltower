"""Redo the geometric PatchMatch pass for views that have a photometric depth map but no geometric one,
then mark the pm stage done and hand back to run_recon.py (fuse, mesh).

Why: the 2026-12-04 pm run silently skipped 32 views in its geometric pass (CUDA run aborted right after
initialization, no error logged) and then crashed on exit (0xC0000409) after writing view 917/917.
patch-match.cfg is backed up to patch-match.full.cfg and restored afterwards.
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLMAP = r"C:\Colmap\bin\colmap.exe"
DENSE = HERE / "dense"
DM = DENSE / "stereo" / "depth_maps"
CFG, FULL = DENSE / "stereo" / "patch-match.cfg", DENSE / "stereo" / "patch-match.full.cfg"


def missing() -> list[str]:
    photo = {p.name[: -len(".photometric.bin")] for p in DM.glob("*.photometric.bin")}
    geo = {p.name[: -len(".geometric.bin")] for p in DM.glob("*.geometric.bin")}
    return sorted(photo - geo)


if not FULL.exists():
    shutil.copy2(CFG, FULL)
for attempt in range(1, 4):
    todo = missing()
    print(f"attempt {attempt}: {len(todo)} views without a geometric depth map", flush=True)
    if not todo:
        break
    CFG.write_text("".join(f"{n}\n__auto__, 20\n" for n in todo))
    with open(HERE / "log.txt", "a", encoding="utf-8") as fh:
        fh.write(f"\n$ colmap patch_match_stereo (redo {len(todo)} geometric views)\n"); fh.flush()
        rc = subprocess.run([COLMAP, "patch_match_stereo", "--workspace_path", str(DENSE),
                             "--workspace_format", "COLMAP", "--PatchMatchStereo.geom_consistency", "1",
                             "--PatchMatchStereo.max_image_size", "2000", "--PatchMatchStereo.num_iterations", "5",
                             "--PatchMatchStereo.filter_min_ncc", "0.1", "--PatchMatchStereo.cache_size", "24"],
                            stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"  patch_match_stereo exit {rc}", flush=True)
shutil.copy2(FULL, CFG)
left = missing()
if left:
    sys.exit(f"still missing geometric maps: {left}")
sf = HERE / "stage"
done = sf.read_text().split()
if "pm" not in done:
    sf.write_text(" ".join(done + ["pm"]))
print("pm complete; running fuse + mesh", flush=True)
subprocess.run([sys.executable, "-u", str(HERE / "run_recon.py")], check=True)
