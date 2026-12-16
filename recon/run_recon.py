"""Bell tower: add outside photos (web/clean) to the 878-frame 4K model, then build a dense model and mesh.

    python recon/run_recon.py              (re-run skips finished stages; see recon/stage)
    python recon/run_recon.py --until reg  (stop after a stage)

Inputs : recon/images        = the 878 video frames (hard links to splat/frames/images) + 150 outside photos
         recon/database.db   = copy of splat/colmap/database.db (frames already extracted + matched)
         recon/sparse_in     = copy of splat/colmap/sparse/0 (878/878 registered, incremental mapper)
Stages : extract  SIFT on the new photos only, one SIMPLE_RADIAL camera per photo
         vocab    vocab-tree retrieval: each new photo vs its 100 most similar images
         webpairs every new photo vs every other new photo
         reg      image_registrator into the frame model
         tri      point_triangulator (new tracks through the new photos)
         reg2/tri2 second registration + triangulation pass
         ba       global bundle adjustment
         clean    drop new photos that registered badly (few inliers / high error)
         und      undistort -> recon/dense
         pm       PatchMatch stereo (geometric consistency)
         fuse     stereo_fusion -> recon/dense/fused.ply
         mesh     poisson_mesher -> recon/dense/meshed-poisson.ply
On this 16 GB laptop the fuse stage was done by recon/fuse_chunks.py (16 spatial chunks, merged).
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLMAP = r"C:\Colmap\bin\colmap.exe"
IMAGES, DB = HERE / "images", HERE / "database.db"
NEW = HERE / "new_images.txt"
LOG = HERE / "log.txt"
DENSE = HERE / "dense"
STAGES = ["extract", "vocab", "webpairs", "reg", "tri", "reg2", "tri2", "ba", "clean", "und", "pm", "fuse", "mesh"]


def run(*args: str) -> None:
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ colmap {' '.join(args)}\n"); fh.flush()
        rc = subprocess.run([COLMAP, *args], stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"  {args[0]}: {(time.time() - t0) / 60:.1f} min (exit {rc})", flush=True)
    if rc:
        raise SystemExit(f"{args[0]} failed, see {LOG}")


def stats(path: Path) -> str:
    out = subprocess.run([COLMAP, "model_analyzer", "--path", str(path)], capture_output=True, text=True)
    keep = ("Cameras", "Registered images", "Points", "Mean track length", "Mean reprojection error")
    return "\n".join("    " + l.split("] ", 1)[-1] for l in (out.stdout + out.stderr).splitlines()
                     if any(k + ":" in l for k in keep))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--until", choices=STAGES)
    a = ap.parse_args()
    sf = HERE / "stage"
    done = sf.read_text().split() if sf.exists() else []
    new = NEW.read_text().split()
    print(f"{len(list(IMAGES.glob('*.jpg')))} images, {len(new)} new", flush=True)

    for st in STAGES:
        if st in done:
            continue
        print(f"[{st}]", flush=True)
        if st == "extract":
            run("feature_extractor", "--database_path", str(DB), "--image_path", str(IMAGES),
                "--image_list_path", str(NEW),
                "--ImageReader.camera_model", "SIMPLE_RADIAL", "--ImageReader.single_camera", "0",
                "--ImageReader.default_focal_length_factor", "1.2",
                "--FeatureExtraction.type", "SIFT", "--FeatureExtraction.use_gpu", "1",
                "--FeatureExtraction.max_image_size", "3200",
                "--SiftExtraction.max_num_features", "12000")
        elif st == "vocab":
            run("vocab_tree_matcher", "--database_path", str(DB),
                "--VocabTreeMatching.match_list_path", str(NEW),
                "--VocabTreeMatching.num_images", "100", "--FeatureMatching.use_gpu", "1")
        elif st == "webpairs":
            pairs = HERE / "web_pairs.txt"
            pairs.write_text("\n".join(f"{x} {y}" for x, y in itertools.combinations(new, 2)))
            run("matches_importer", "--database_path", str(DB), "--match_list_path", str(pairs),
                "--match_type", "pairs", "--FeatureMatching.use_gpu", "1")
        elif st == "reg":
            (HERE / "sparse_reg").mkdir(exist_ok=True)
            run("image_registrator", "--database_path", str(DB), "--input_path", str(HERE / "sparse_in"),
                "--output_path", str(HERE / "sparse_reg"))
            print(stats(HERE / "sparse_reg"), flush=True)
        elif st == "tri":
            (HERE / "sparse_tri").mkdir(exist_ok=True)
            run("point_triangulator", "--database_path", str(DB), "--image_path", str(IMAGES),
                "--input_path", str(HERE / "sparse_reg"), "--output_path", str(HERE / "sparse_tri"),
                "--Mapper.ba_refine_focal_length", "1", "--Mapper.ba_refine_extra_params", "1")
            print(stats(HERE / "sparse_tri"), flush=True)
        elif st in ("reg2", "tri2"):
            # second pass: tracks added through the first-pass photos let more photos register
            src, dst = ("sparse_tri", "sparse_reg2") if st == "reg2" else ("sparse_reg2", "sparse_tri2")
            (HERE / dst).mkdir(exist_ok=True)
            if st == "reg2":
                run("image_registrator", "--database_path", str(DB), "--input_path", str(HERE / src),
                    "--output_path", str(HERE / dst), "--Mapper.abs_pose_min_num_inliers", "20")
            else:
                run("point_triangulator", "--database_path", str(DB), "--image_path", str(IMAGES),
                    "--input_path", str(HERE / src), "--output_path", str(HERE / dst))
            print(stats(HERE / dst), flush=True)
        elif st == "ba":
            (HERE / "sparse_ba").mkdir(exist_ok=True)
            run("bundle_adjuster", "--input_path", str(HERE / "sparse_tri2"),
                "--output_path", str(HERE / "sparse_ba"), "--BundleAdjustmentCeres.max_num_iterations", "60")
            print(stats(HERE / "sparse_ba"), flush=True)
        elif st == "clean":
            subprocess.run([sys.executable, "-P", "-E", str(HERE / "clean_model.py")], check=True)
            print(stats(HERE / "sparse"), flush=True)
        elif st == "und":
            run("image_undistorter", "--image_path", str(IMAGES), "--input_path", str(HERE / "sparse"),
                "--output_path", str(DENSE), "--output_type", "COLMAP", "--max_image_size", "2400")
        elif st == "pm":
            run("patch_match_stereo", "--workspace_path", str(DENSE), "--workspace_format", "COLMAP",
                "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.max_image_size", "2000",
                "--PatchMatchStereo.num_iterations", "5", "--PatchMatchStereo.filter_min_ncc", "0.1",
                "--PatchMatchStereo.cache_size", "6")  # GB; 24 exceeded this 16 GB laptop's RAM
        elif st == "fuse":
            run("stereo_fusion", "--workspace_path", str(DENSE), "--workspace_format", "COLMAP",
                "--input_type", "geometric", "--output_path", str(DENSE / "fused.ply"),
                "--StereoFusion.min_num_pixels", "4", "--StereoFusion.max_image_size", "2000",
                # 16 GB laptop: stream depth maps through a 6 GB cache (loading all 917 at once crashed)
                "--StereoFusion.use_cache", "1", "--StereoFusion.cache_size", "6",
                "--StereoFusion.num_threads", "8")
        elif st == "mesh":
            run("poisson_mesher", "--input_path", str(DENSE / "fused.ply"),
                "--output_path", str(DENSE / "meshed-poisson.ply"),
                "--PoissonMeshing.depth", "12", "--PoissonMeshing.trim", "8")
            # delaunay_mesher dropped: with 33M fused points it needed ~9.5 min per image (~6 days) and
            # swapped this 16 GB laptop to a halt. Poisson only.
        done.append(st); sf.write_text(" ".join(done))
        if st == a.until:
            break
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
