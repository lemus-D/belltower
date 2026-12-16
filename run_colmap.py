"""
COLMAP sparse reconstruction of the belltower dataset with three different
feature-extraction + matching configurations.

    python run_colmap.py                 (expects dataset/images from preprocess_belltower.py)

Configs
  c1_sift_exhaustive        SIFT (GPU, default)                 + exhaustive, NN/ratio-test matching
  c2_siftdsp_vocabtree      SIFT + affine shape + DSP (CPU)      + vocabulary-tree retrieval (50 NN)
  c3_aliked_exhaustive      ALIKED-N16ROT learned features (CPU) + exhaustive, learned brute-force matcher

Layout (under belltower_proj/colmap/<config>/):
    database.db     features + matches for that config
    sparse/<k>/     reconstructed model(s) (bin + txt)
    <config>.ini    project file -> COLMAP GUI: File > Open project
    log.txt         full COLMAP output
    stats.json      timings + statistics
colmap/results.md / results.json   comparison of all three

Camera settings shared by every config (iPhone 14 main camera, 4K video):
  * single_camera = 1   one phone, one lens, one resolution -> shared intrinsics.
  * SIMPLE_RADIAL       (f, cx, cy, k). The iPhone ISP already removes most lens
                        distortion from video; one radial term absorbs the residual.
  * focal prior         frames carry no EXIF; f = 0.78 * long side as a starting
                        point (refined by bundle adjustment).
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
COLMAP = Path(r"C:\Colmap\bin\colmap.exe")
IMAGES = HERE / "dataset" / "images"
OUT = HERE / "colmap"
FOCAL_FACTOR = 0.78

CONFIGS = {
    "c1_sift_exhaustive": {
        "label": "SIFT (GPU) + exhaustive",
        "extract": ["--FeatureExtraction.type", "SIFT", "--FeatureExtraction.use_gpu", "1",
                    "--SiftExtraction.max_num_features", "8192"],
        "match": ["exhaustive_matcher", "--FeatureMatching.type", "SIFT_BRUTEFORCE",
                  "--FeatureMatching.use_gpu", "1"],
    },
    "c2_siftdsp_vocabtree": {
        "label": "SIFT + affine shape + DSP (CPU) + vocab tree",
        # Affine-shape estimation and domain-size pooling make SIFT descriptors more
        # robust to viewpoint change (oblique views of the colonnade / tower); both
        # are CPU-only in COLMAP.
        "extract": ["--FeatureExtraction.type", "SIFT", "--FeatureExtraction.use_gpu", "0",
                    "--SiftExtraction.max_num_features", "8192",
                    "--SiftExtraction.estimate_affine_shape", "1",
                    "--SiftExtraction.domain_size_pooling", "1"],
        "match": ["vocab_tree_matcher", "--VocabTreeMatching.num_images", "50",
                  "--FeatureMatching.type", "SIFT_BRUTEFORCE",
                  "--FeatureMatching.use_gpu", "1"],
    },
    "c3_aliked_exhaustive": {
        "label": "ALIKED (learned, CPU) + exhaustive",
        # ONNX GPU inference needs cuDNN 9, which isn't installed -> CPU.
        "extract": ["--FeatureExtraction.type", "ALIKED_N16ROT", "--FeatureExtraction.use_gpu", "0",
                    "--AlikedExtraction.max_num_features", "4096"],
        "match": ["exhaustive_matcher", "--FeatureMatching.type", "ALIKED_BRUTEFORCE",
                  "--FeatureMatching.use_gpu", "0"],
    },
}


def run(cmd: list[str], log: Path) -> float:
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ colmap {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.run([str(COLMAP)] + cmd, stdout=fh, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    print(f"    {cmd[0]}: {dt / 60:.1f} min (exit {p.returncode})", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed - see {log}")
    return dt


def db_stats(db: Path) -> dict:
    con = sqlite3.connect(db)
    c = con.cursor()
    kp = c.execute("SELECT COALESCE(SUM(rows),0), COUNT(*) FROM keypoints").fetchone()
    verified = c.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()[0]
    inl = c.execute("SELECT COALESCE(SUM(rows),0) FROM two_view_geometries").fetchone()[0]
    tried = c.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    con.close()
    return {"keypoints_total": kp[0], "keypoints_per_image": round(kp[0] / max(kp[1], 1)),
            "pairs_tried": tried, "pairs_verified": verified, "verified_inlier_matches": inl}


def analyze_model(model: Path, log: Path) -> dict:
    out = subprocess.run([str(COLMAP), "model_analyzer", "--path", str(model)],
                         capture_output=True, text=True)
    text = out.stdout + out.stderr
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ colmap model_analyzer --path {model}\n{text}")
    keys = {"Cameras": "cameras", "Images": "images", "Registered images": "registered_images",
            "Points": "points3D", "Observations": "observations",
            "Mean track length": "mean_track_length",
            "Mean observations per image": "mean_obs_per_image",
            "Mean reprojection error": "mean_reproj_error_px"}
    stats = {}
    for line in text.splitlines():
        for k, v in keys.items():
            if f"] {k}:" in line:
                val = line.split(f"{k}:")[-1].strip().replace("px", "").strip()
                try:
                    stats[v] = float(val) if "." in val else int(val)
                except ValueError:
                    stats[v] = val
    subprocess.run([str(COLMAP), "model_converter", "--input_path", str(model),
                    "--output_path", str(model), "--output_type", "TXT"], capture_output=True)
    cams = model / "cameras.txt"
    if cams.exists():
        for line in cams.read_text().splitlines():
            if line and not line.startswith("#"):
                stats["camera"] = line.split(maxsplit=1)[1]
    return stats


def main() -> None:
    imgs = sorted(IMAGES.glob("*.jpg"))
    if len(imgs) < 150:
        sys.exit(f"only {len(imgs)} images in {IMAGES}")
    h, w = cv2.imread(str(imgs[0])).shape[:2]
    cam_params = f"{FOCAL_FACTOR * max(w, h):.1f},{w / 2:.1f},{h / 2:.1f},0"
    camera = ["--ImageReader.camera_model", "SIMPLE_RADIAL", "--ImageReader.single_camera", "1",
              "--ImageReader.camera_params", cam_params,
              "--FeatureExtraction.max_image_size", str(max(w, h))]
    print(f"{len(imgs)} images, {w}x{h}; SIMPLE_RADIAL prior f,cx,cy,k = {cam_params}", flush=True)
    OUT.mkdir(exist_ok=True)
    results = {"images": len(imgs), "image_size": f"{w}x{h}", "camera_prior": cam_params, "runs": {}}

    for name, cfg in CONFIGS.items():
        d = OUT / name
        d.mkdir(exist_ok=True)
        db, log, sparse = d / "database.db", d / "log.txt", d / "sparse"
        stats_f = d / "stats.json"
        st = json.loads(stats_f.read_text()) if stats_f.exists() else {}
        st["label"] = cfg["label"]
        (d / f"{name}.ini").write_text(f"database_path={db}\nimage_path={IMAGES}\n", encoding="utf-8")

        if "extraction_s" not in st:
            db.unlink(missing_ok=True)
            print(f"[{name}] feature extraction ...", flush=True)
            st["extraction_s"] = run(["feature_extractor", "--database_path", str(db),
                                      "--image_path", str(IMAGES)] + camera + cfg["extract"], log)
            stats_f.write_text(json.dumps(st, indent=2))
        if "matching_s" not in st:
            print(f"[{name}] matching ...", flush=True)
            st["matching_s"] = run(cfg["match"] + ["--database_path", str(db)], log)
            stats_f.write_text(json.dumps(st, indent=2))
        st.update(db_stats(db))
        if "mapping_s" not in st:
            sparse.mkdir(exist_ok=True)
            print(f"[{name}] mapping ...", flush=True)
            try:
                st["mapping_s"] = run(["mapper", "--database_path", str(db), "--image_path", str(IMAGES),
                                       "--output_path", str(sparse),
                                       "--Mapper.ba_refine_focal_length", "1",
                                       "--Mapper.ba_refine_extra_params", "1"], log)
            except RuntimeError as e:
                st["mapping_error"] = str(e)
        models = sorted(p for p in sparse.iterdir() if (p / "points3D.bin").exists()) if sparse.exists() else []
        st["models"] = {p.name: analyze_model(p, log) for p in models}
        stats_f.write_text(json.dumps(st, indent=2))
        results["runs"][name] = st

    lines = ["# Belltower COLMAP comparison\n",
             f"{len(imgs)} images ({w}x{h}), SIMPLE_RADIAL, single camera, prior f,cx,cy,k = {cam_params}\n",
             "| config | extract min | match min | map min | keypoints/img | pairs tried | verified pairs | models | registered (largest) | 3D points | track len | reproj px | refined camera |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in results["runs"].items():
        ms = r.get("models", {})
        big = max(ms.values(), key=lambda s: s.get("registered_images", 0), default={})
        lines.append(
            f"| {name} | {r.get('extraction_s', 0) / 60:.1f} | {r.get('matching_s', 0) / 60:.1f} | "
            f"{r.get('mapping_s', 0) / 60:.1f} | {r['keypoints_per_image']} | {r['pairs_tried']} | "
            f"{r['pairs_verified']} | {len(ms)} | {big.get('registered_images', '-')}/{len(imgs)} | "
            f"{big.get('points3D', '-')} | {big.get('mean_track_length', '-')} | "
            f"{big.get('mean_reproj_error_px', '-')} | {big.get('camera', '-')} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
