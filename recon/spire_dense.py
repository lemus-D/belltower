"""Depth maps + fused points for the 13 spire photos only, reusing the 917 existing depth maps.

Valid because add_spire.py kept every existing pose fixed (checked: max pose change 1e-15, intrinsics unchanged),
so the undistorted images and depth maps of the old images are identical in the new workspace.
  recon/sparse_final -> recon/dense_spire (undistort all 930, hard-link the old depth/normal maps)
  PatchMatch (photometric + geometric) for the 13 new refs only -> fuse those 13 -> dense_spire/fused.ply
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_recon import run  # noqa: E402

OLD, NEW = HERE / "dense", HERE / "dense_spire"
spire = [l.split("\t")[0].strip() for l in (HERE / "run_spire.out").read_text().splitlines() if l.startswith("  s_spire_")]
drop = set((HERE / "spire_drop.txt").read_text().split())
spire = [s for s in spire if s not in drop]
print(len(spire), "spire photos:", " ".join(spire), flush=True)

if not (NEW / "stereo" / "patch-match.cfg").exists():
    run("image_undistorter", "--image_path", str(HERE / "images"), "--input_path", str(HERE / "sparse_final"),
        "--output_path", str(NEW), "--output_type", "COLMAP", "--max_image_size", "2400")
for sub in ("depth_maps", "normal_maps"):
    (NEW / "stereo" / sub).mkdir(parents=True, exist_ok=True)
    for f in (OLD / "stereo" / sub).glob("*.bin"):
        dst = NEW / "stereo" / sub / f.name
        if not dst.exists():
            os.link(f, dst)
(NEW / "stereo" / "patch-match.cfg").write_text("".join(f"{n}\n__auto__, 20\n" for n in spire))
run("patch_match_stereo", "--workspace_path", str(NEW), "--workspace_format", "COLMAP",
    "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.max_image_size", "2000",
    "--PatchMatchStereo.num_iterations", "5", "--PatchMatchStereo.filter_min_ncc", "0.1",
    "--PatchMatchStereo.cache_size", "6")
ok = [n for n in spire if (NEW / "stereo" / "normal_maps" / f"{n}.geometric.bin").exists()]
print(f"geometric maps: {len(ok)}/{len(spire)}", flush=True)
(NEW / "stereo" / "fusion.cfg").write_text("\n".join(ok) + "\n")
run("stereo_fusion", "--workspace_path", str(NEW), "--workspace_format", "COLMAP", "--input_type", "geometric",
    "--output_path", str(NEW / "fused.ply"), "--StereoFusion.min_num_pixels", "3",
    "--StereoFusion.max_image_size", "2000")
print("done", flush=True)
