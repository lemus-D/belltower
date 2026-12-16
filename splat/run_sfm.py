"""COLMAP SfM for the splat dataset (splat/frames/images, ~880 native-4K frames).

    python splat/run_sfm.py            (re-run skips finished stages)

Stages -> splat/colmap/
  1. SIFT on the GPU, shared SIMPLE_RADIAL camera (the setup that worked for the homework).
  2. Sequential matching inside each clip + vocab-tree retrieval across clips.
  3. Global mapper (GLOMAP in COLMAP 4.x); falls back to the incremental mapper.
  4. Undistort to PINHOLE -> splat/colmap/undistorted (images/ + sparse/), the input the splat trainers read.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLMAP = r"C:\Colmap\bin\colmap.exe"
IMAGES = HERE / "frames" / "images"
OUT = HERE / "colmap"
DB, SPARSE, UND = OUT / "database.db", OUT / "sparse", OUT / "undistorted"
LOG = OUT / "log.txt"
W, H = 2160, 3840


def run(*args: str) -> None:
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ colmap {' '.join(args)}\n")
        fh.flush()
        rc = subprocess.run([COLMAP, *args], stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"{args[0]}: {(time.time() - t0) / 60:.1f} min (exit {rc})", flush=True)
    if rc:
        raise SystemExit(f"{args[0]} failed, see {LOG}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    n = len(list(IMAGES.glob("*.jpg")))
    print(f"{n} images", flush=True)
    done = (OUT / "stage").read_text().split() if (OUT / "stage").exists() else []

    def mark(s: str) -> None:
        done.append(s)
        (OUT / "stage").write_text(" ".join(done))

    if "extract" not in done:
        run("feature_extractor", "--database_path", str(DB), "--image_path", str(IMAGES),
            "--ImageReader.camera_model", "SIMPLE_RADIAL", "--ImageReader.single_camera", "1",
            "--ImageReader.camera_params", f"{0.78 * H:.1f},{W / 2:.1f},{H / 2:.1f},0",
            "--FeatureExtraction.type", "SIFT", "--FeatureExtraction.use_gpu", "1",
            "--FeatureExtraction.max_image_size", "3200",
            "--SiftExtraction.max_num_features", "12000")
        mark("extract")
    if "seq" not in done:
        # file names sort in capture order within each clip (<clip>_f<frame>.jpg)
        run("sequential_matcher", "--database_path", str(DB),
            "--SequentialMatching.overlap", "15", "--SequentialMatching.quadratic_overlap", "1",
            "--FeatureMatching.use_gpu", "1")
        mark("seq")
    if "vocab" not in done:
        run("vocab_tree_matcher", "--database_path", str(DB),
            "--VocabTreeMatching.num_images", "40", "--FeatureMatching.use_gpu", "1")
        mark("vocab")
    if "map" not in done:
        SPARSE.mkdir(exist_ok=True)
        try:
            run("global_mapper", "--database_path", str(DB), "--image_path", str(IMAGES),
                "--output_path", str(SPARSE))
        except SystemExit:
            print("global mapper failed, trying the incremental mapper", flush=True)
            run("mapper", "--database_path", str(DB), "--image_path", str(IMAGES),
                "--output_path", str(SPARSE))
        mark("map")
    models = sorted(p for p in SPARSE.iterdir() if p.is_dir())
    best = max(models, key=lambda p: (p / "images.bin").stat().st_size)
    print("models:", [m.name for m in models], "using", best.name, flush=True)
    subprocess.run([COLMAP, "model_analyzer", "--path", str(best)])
    if "undistort" not in done:
        run("image_undistorter", "--image_path", str(IMAGES), "--input_path", str(best),
            "--output_path", str(UND), "--output_type", "COLMAP")
        mark("undistort")
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
