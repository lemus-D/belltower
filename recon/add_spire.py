"""Round 2: register the hand-picked spire/top photos (web/clean_spire) into the finished model recon/sparse,
keeping every existing camera pose fixed so the 917 existing depth maps stay valid.

recon/sparse (917 imgs) -> sparse_spire_reg -> sparse_spire_tri -> sparse_spire_reg2 -> sparse_spire (final)
"""
import itertools
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_recon import run, stats  # noqa: E402  (same COLMAP wrapper + log.txt)

IMAGES, DB = HERE / "images", HERE / "database.db"
SRC = HERE.parent / "web" / "clean_spire"
PICK = "010 016 022 023 029 033 040 041 042 044 056 068 071 076 080 081 085 087 096".split()  # visual check
LIST = HERE / "spire_images.txt"

new = []
for n in PICK:
    name = f"s_spire_{n}.jpg"
    if not (IMAGES / name).exists():
        shutil.copy2(SRC / name, IMAGES / name)
    new.append(name)
LIST.write_text("\n".join(new))
stage = HERE / "stage_spire"
done = stage.read_text().split() if stage.exists() else []


def step(name, fn):
    if name in done:
        return
    print(f"[{name}]", flush=True); fn(); done.append(name); stage.write_text(" ".join(done))


step("extract", lambda: run(
    "feature_extractor", "--database_path", str(DB), "--image_path", str(IMAGES), "--image_list_path", str(LIST),
    "--ImageReader.camera_model", "SIMPLE_RADIAL", "--ImageReader.single_camera", "0",
    "--ImageReader.default_focal_length_factor", "1.2", "--FeatureExtraction.type", "SIFT",
    "--FeatureExtraction.use_gpu", "1", "--FeatureExtraction.max_image_size", "3200",
    "--SiftExtraction.max_num_features", "12000"))
def pairs():
    # new vs new, and new vs EVERY image already in the model (~20k pairs; vocab-tree indexing of all
    # 1047 images alone would take ~45 min at 2.7 s/image)
    model = [l.split()[9] for i, l in enumerate(
        x for x in (HERE / "sparse_txt" / "images.txt").read_text().splitlines() if x and not x.startswith("#"))
        if i % 2 == 0]
    p = set(itertools.combinations(new, 2)) | {(a, b) for a in new for b in model}
    f = HERE / "spire_pairs.txt"; f.write_text("\n".join(f"{a} {b}" for a, b in sorted(p)))
    run("matches_importer", "--database_path", str(DB), "--match_list_path", str(f), "--match_type", "pairs",
        "--FeatureMatching.use_gpu", "1")


step("pairs", pairs)


def reg(src, dst, extra=()):
    (HERE / dst).mkdir(exist_ok=True)
    run("image_registrator", "--database_path", str(DB), "--input_path", str(HERE / src),
        "--output_path", str(HERE / dst), "--Mapper.fix_existing_frames", "1", *extra)
    print(stats(HERE / dst), flush=True)


def tri(src, dst):
    (HERE / dst).mkdir(exist_ok=True)
    run("point_triangulator", "--database_path", str(DB), "--image_path", str(IMAGES),
        "--input_path", str(HERE / src), "--output_path", str(HERE / dst), "--Mapper.fix_existing_frames", "1")
    print(stats(HERE / dst), flush=True)


step("reg", lambda: reg("sparse", "sparse_spire_reg"))
step("tri", lambda: tri("sparse_spire_reg", "sparse_spire_tri"))
step("reg2", lambda: reg("sparse_spire_tri", "sparse_spire_reg2", ("--Mapper.abs_pose_min_num_inliers", "20")))
step("tri2", lambda: tri("sparse_spire_reg2", "sparse_spire"))
txt = HERE / "sparse_spire_txt"; txt.mkdir(exist_ok=True)
subprocess.run([r"C:\Colmap\bin\colmap.exe", "model_converter", "--input_path", str(HERE / "sparse_spire"),
                "--output_path", str(txt), "--output_type", "TXT"], check=True, capture_output=True)
lines = [l for l in (txt / "images.txt").read_text().splitlines() if l and not l.startswith("#")]
got = []
for head, pts in zip(lines[0::2], lines[1::2]):
    if head.split()[9] in new:
        got.append((head.split()[9], sum(1 for v in pts.split()[2::3] if v != "-1")))
print(f"spire photos registered: {len(got)}/{len(new)}")
for n, o in sorted(got, key=lambda r: -r[1]):
    print(f"  {n}\t{o} observations")
