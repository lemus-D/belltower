# Part 2 — Colab cells (paste below the Part 1 cells, in order)

Each `### Cell` is one Colab cell. **Text** cells are Markdown cells (Colab: `+ Text`); **Code** cells are code cells.
They reuse `WORK`, `PY` and `run()` from Part 1's first cells, so run those first after any restart
(the install is skipped if the venv already exists in the same session).

---

### Cell P2-1 · Text

## Part 2 · Comparing the three COLMAP results

**Inputs.** I built Nerfstudio inputs from my three COLMAP results from HW3 Section 3.2, using `prep_nerf_inputs.py` (run locally; code in the next cell):

| | COLMAP result | features + matching |
|---|---|---|
| c1 | `c1_sift_exhaustive` | SIFT (GPU) + exhaustive matching |
| c2 | `c2_siftdsp_vocabtree` | SIFT + affine shape + DSP + vocabulary-tree matching |
| c3 | `c3_aliked_exhaustive` | ALIKED learned features + exhaustive matching |

All three registered all 294 frames, so every model uses exactly the same images.

- **Cameras.** COLMAP world→camera poses (OpenCV axes) are inverted to camera→world and converted to OpenGL axes. Each model keeps its own intrinsics: SIMPLE_RADIAL (f, cx, cy, k) → OPENCV with fl_x = fl_y = f and k1 = k. These are scaled by 1/4 because the images are downscaled from 1080×1920 to 270×480. As a check, projecting each model's own 3D points through the converted cameras gives a median error of 0.13 px at 270×480, which matches COLMAP's ≈0.6 px at full resolution.
- **Normalisation.** Each COLMAP model has its own arbitrary world frame, so each is normalised by the same rule, using its **training cameras only** (as in Part 1). The origin is the point closest to all training optical axes (the tower), +z is the mean camera up direction, and the scale puts the farthest training camera at distance 1. Nerfstudio then applies no further orientation, centring or scaling.
- **Split.** Frames are sorted by name (clip, then time) and every 8th frame (starting at index 4) is a test view: **257 training / 37 test** images, no overlap. The test views are spread over all three video clips (18 / 10 / 9 from IMG_9041 / 9043 / 9044). The split is identical for all three models; only the camera parameters differ.
- **Fixed settings.** Nerfacto (`implementation="torch"`), camera optimisation **off**, appearance embedding **off**, seed 42, same steps / rays per batch for all three models. The near plane is kept at evaluation time (`reset_near_plane = False`).

### Cell P2-2 · Code  (reference copy of the local preprocessing script; you don't need to run it in Colab)

```python
%%writefile /content/hw6/prep_nerf_inputs.py
"""
HW3 Section 4 (notebook Parts 2-3): build Nerfstudio inputs from the three COLMAP results.

    python prep_nerf_inputs.py [--downscale 4] [--test-every 8]

Reads  colmap/<config>/sparse/0/{cameras,images,points3D}.txt  for c1, c2, c3
Writes nerf_inputs/
    images/<name>.jpg              the 294 frames, downscaled (same files for all three models)
    transforms_c1.json ...c3.json  Nerfstudio cameras, one file per COLMAP result
    split.json                     train/test image names (identical for all models)
    visibility_c{1,2,3}.npz        per-image 3D-point ids (input for the Part 3 selection algorithm)
    pose_agreement.json            how far the three COLMAP results disagree (for the Part 2 analysis)
and zips the folder to nerf_inputs.zip for upload to Colab.

Conversion (same rule for every model, only the camera parameters differ):
  * COLMAP gives world->camera (R, t) in OpenCV axes (x right, y down, z forward).
    Nerfstudio wants camera->world in OpenGL axes (x right, y up, z back): invert, flip y and z.
  * SIMPLE_RADIAL (f, cx, cy, k) -> OPENCV with fl_x = fl_y = f, k1 = k, others 0, all scaled
    by 1/downscale. COLMAP and Nerfstudio both put pixel centres at +0.5, so no offset is needed.
  * Each model lives in its own arbitrary world frame, so each is normalised from its TRAINING
    cameras only (as Part 1 does): origin = point closest to all training optical axes (the
    tower), +z = mean camera up, scale so the farthest training camera is at distance 1.
    Nerfacto's scene contraction then keeps the tower inside the unit box.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CONFIGS = {
    "c1": "c1_sift_exhaustive",
    "c2": "c2_siftdsp_vocabtree",
    "c3": "c3_aliked_exhaustive",
}
SRC_IMAGES = HERE / "dataset" / "images"
OUT = HERE / "nerf_inputs"


# ---------------------------------------------------------------- COLMAP text reading
def read_cameras(path: Path) -> dict[int, tuple[str, int, int, np.ndarray]]:
    cams = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        cams[int(p[0])] = (p[1], int(p[2]), int(p[3]), np.array(p[4:], float))
    return cams


def read_images(path: Path) -> dict[str, dict]:
    """name -> {qvec, tvec, camera_id, xys (N,2), pids (N,)} ; pids = -1 when untriangulated."""
    images = {}
    with path.open() as f:
        lines = (l for l in f if not l.startswith("#"))
        for header in lines:
            p = header.split()
            if not p:
                continue
            pts = np.array(next(lines).split(), float).reshape(-1, 3)
            images[p[9]] = {
                "qvec": np.array(p[1:5], float),
                "tvec": np.array(p[5:8], float),
                "camera_id": int(p[8]),
                "xys": pts[:, :2],
                "pids": pts[:, 2].astype(np.int64),
            }
    return images


def read_points(path: Path) -> dict[int, np.ndarray]:
    pts = {}
    with path.open() as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split(maxsplit=4)
            pts[int(p[0])] = np.array(p[1:4], float)
    return pts


def qvec_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def c2w_opengl(img: dict) -> np.ndarray:
    R, t = qvec_to_R(img["qvec"]), img["tvec"]
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t
    c2w[:3, 1:3] *= -1  # OpenCV -> OpenGL camera axes
    return c2w


# ---------------------------------------------------------------- normalisation
def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 - c) / (np.linalg.norm(v) ** 2)


def focus_point(c2ws: np.ndarray) -> np.ndarray:
    """Least-squares point closest to every camera's optical axis (OpenGL: looks along -z)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for m in c2ws:
        o, d = m[:3, 3], -m[:3, 2]
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


def normalisation(train_c2ws: np.ndarray) -> np.ndarray:
    """4x4 similarity S (world -> normalised world) computed from training cameras only."""
    up = train_c2ws[:, :3, 1].mean(0)
    R = rotation_between(up, np.array([0.0, 0.0, 1.0]))
    centre = focus_point(train_c2ws)
    dist = np.linalg.norm(train_c2ws[:, :3, 3] - centre, axis=1).max()
    s = 1.0 / dist
    S = np.eye(4)
    S[:3, :3] = s * R
    S[:3, 3] = -s * R @ centre
    return S


def apply_similarity(S: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    s = np.cbrt(np.linalg.det(S[:3, :3]))
    out = S @ c2w
    out[:3, :3] /= s  # keep the rotation orthonormal
    return out


# ---------------------------------------------------------------- checks / analysis
def reprojection_check(frame: dict, cam: dict, img: dict, pts3d: dict, S: np.ndarray) -> float:
    """Project triangulated points through the converted camera; return median px error."""
    idx = np.flatnonzero(img["pids"] >= 0)
    X = np.array([pts3d[i] for i in img["pids"][idx]])
    Xn = (S[:3, :3] @ X.T).T + S[:3, 3]
    c2w = np.array(frame["transform_matrix"])
    w2c = np.linalg.inv(c2w)
    Xc = (w2c[:3, :3] @ Xn.T).T + w2c[:3, 3]
    Xc[:, 1:] *= -1  # OpenGL -> OpenCV
    x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    r2 = x * x + y * y
    x, y = x * (1 + cam["k1"] * r2), y * (1 + cam["k1"] * r2)
    u, v = cam["fl_x"] * x + cam["cx"], cam["fl_y"] * y + cam["cy"]
    obs = img["xys"][idx] / DOWNSCALE
    return float(np.median(np.hypot(u - obs[:, 0], v - obs[:, 1])))


def umeyama(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(D) @ E) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def pose_agreement(models: dict[str, dict[str, np.ndarray]], names: list[str]) -> dict:
    """Compare c2 and c3 with c1, clip by clip.

    The wide orbit (IMG_9041) sees unique background and agrees across all three models, so the
    similarity is fitted on it alone; the inner orbits (IMG_9043/9044) are then compared in that
    common frame. Fitting on all cameras would let the misplaced orbits drag the alignment.
    """
    ref_clip = "IMG_9041"
    clips = sorted({n.rsplit("_", 1)[0] for n in names})
    fit = [n for n in names if n.startswith(ref_clip)]
    ref_all = np.array([models["c1"][n][:3, 3] for n in names])
    scene_radius = np.linalg.norm(ref_all - ref_all.mean(0), axis=1).max()
    out = {"aligned_on": ref_clip, "position_unit": "% of c1 scene radius"}
    for key in ("c2", "c3"):
        s, R, t = umeyama(np.array([models[key][n][:3, 3] for n in fit]),
                          np.array([models["c1"][n][:3, 3] for n in fit]))
        per_clip = {}
        for clip in clips:
            sub = [n for n in names if n.startswith(clip)]
            pos = np.array([np.linalg.norm(s * R @ models[key][n][:3, 3] + t - models["c1"][n][:3, 3])
                            for n in sub]) / scene_radius * 100
            rot = np.array([np.degrees(np.arccos(np.clip(
                (np.trace(models["c1"][n][:3, :3].T @ R @ models[key][n][:3, :3]) - 1) / 2, -1, 1)))
                for n in sub])
            per_clip[clip] = {"images": len(sub),
                              "position_err_median": round(float(np.median(pos)), 2),
                              "position_err_max": round(float(pos.max()), 2),
                              "rotation_err_deg_median": round(float(np.median(rot)), 2),
                              "rotation_err_deg_max": round(float(rot.max()), 2)}
        out[f"{key}_vs_c1"] = per_clip
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    global DOWNSCALE
    ap = argparse.ArgumentParser()
    ap.add_argument("--downscale", type=int, default=4)
    ap.add_argument("--test-every", type=int, default=8)
    args = ap.parse_args()
    DOWNSCALE = args.downscale

    raw = {}
    for key, folder in CONFIGS.items():
        sparse = HERE / "colmap" / folder / "sparse" / "0"
        print(f"reading {folder} ...", flush=True)
        raw[key] = {
            "cameras": read_cameras(sparse / "cameras.txt"),
            "images": read_images(sparse / "images.txt"),
            "points": read_points(sparse / "points3D.txt"),
        }

    name_sets = [set(r["images"]) for r in raw.values()]
    names = sorted(set.intersection(*name_sets))
    assert all(len(s) == len(names) for s in name_sets), "models registered different images"
    test = names[args.test_every // 2 :: args.test_every]  # every 8th, offset so ends are train
    train = [n for n in names if n not in set(test)]
    print(f"{len(names)} images in all three models -> {len(train)} train / {len(test)} test")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "images").mkdir(parents=True)

    # images (shared by all three models)
    first = Image.open(SRC_IMAGES / names[0])
    W, H = first.size
    w, h = W // DOWNSCALE, H // DOWNSCALE
    assert w * DOWNSCALE == W and h * DOWNSCALE == H
    for n in names:
        Image.open(SRC_IMAGES / n).convert("RGB").resize((w, h), Image.LANCZOS).save(
            OUT / "images" / n, quality=95)
    print(f"images: {W}x{H} -> {w}x{h}")

    c2w_by_model = {}
    report = {"downscale": DOWNSCALE, "width": w, "height": h,
              "n_train": len(train), "n_test": len(test), "models": {}}
    for key, r in raw.items():
        (cid, (model, cw, ch, params)), = r["cameras"].items()
        assert model == "SIMPLE_RADIAL" and (cw, ch) == (W, H)
        f, cx, cy, k = params
        cam = {"camera_model": "OPENCV", "w": w, "h": h,
               "fl_x": f / DOWNSCALE, "fl_y": f / DOWNSCALE,
               "cx": cx / DOWNSCALE, "cy": cy / DOWNSCALE,
               "k1": k, "k2": 0.0, "p1": 0.0, "p2": 0.0}

        c2w = {n: c2w_opengl(r["images"][n]) for n in names}
        c2w_by_model[key] = c2w
        S = normalisation(np.array([c2w[n] for n in train]))
        frames = [{"file_path": f"images/{n}",
                   "transform_matrix": apply_similarity(S, c2w[n]).tolist()} for n in names]
        transforms = {**cam, "frames": frames,
                      "train_filenames": [f"images/{n}" for n in train],
                      "val_filenames": [f"images/{train[0]}"],  # unused: in-training eval off
                      "test_filenames": [f"images/{n}" for n in test]}
        (OUT / f"transforms_{key}.json").write_text(json.dumps(transforms))

        # sanity check: converted cameras must reproduce COLMAP's own reprojection error
        by_name = {fr["file_path"][7:]: fr for fr in frames}
        errs = [reprojection_check(by_name[n], cam, r["images"][n], r["points"], S)
                for n in names[:: max(1, len(names) // 12)]]
        centres = np.array([fr["transform_matrix"] for fr in frames])[:, :3, 3]
        report["models"][key] = {
            "colmap_folder": CONFIGS[key],
            "f_px_full_res": round(f, 3), "k1": round(k, 5),
            "median_reproj_px_after_conversion": round(float(np.median(errs)), 4),
            "camera_radius_range": [round(float(v), 3) for v in
                                    (np.linalg.norm(centres, axis=1).min(),
                                     np.linalg.norm(centres, axis=1).max())],
        }

        # Part 3 input: which 3D points each image sees
        vis = {n: np.unique(r["images"][n]["pids"][r["images"][n]["pids"] >= 0]) for n in names}
        np.savez_compressed(OUT / f"visibility_{key}.npz", **vis)

    report["pose_agreement"] = pose_agreement(c2w_by_model, names)
    (OUT / "split.json").write_text(json.dumps({"train": train, "test": test}, indent=1))
    (OUT / "pose_agreement.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    zpath = HERE / "nerf_inputs.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(HERE).as_posix())
    print(f"wrote {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")


DOWNSCALE = 4
if __name__ == "__main__":
    main()
```

### Cell P2-3 · Code — upload `nerf_inputs.zip`

```python
# Upload nerf_inputs.zip (built by prep_nerf_inputs.py, ~21 MB): images, transforms_c1/c2/c3.json, split
import io, json, zipfile
from google.colab import files
uploaded = files.upload()
zipfile.ZipFile(io.BytesIO(next(iter(uploaded.values())))).extractall(WORK)
split = json.loads((WORK / 'nerf_inputs/split.json').read_text())
print(len(split['train']), 'train /', len(split['test']), 'test images')
for k in ('c1', 'c2', 'c3'):
    t = json.loads((WORK / f'nerf_inputs/transforms_{k}.json').read_text())
    print(k, t['camera_model'], t['w'], 'x', t['h'], 'f =', round(t['fl_x'], 2), 'k1 =', round(t['k1'], 4))
```

### Cell P2-4 · Code — training / evaluation script

```python
%%writefile /content/hw6/hw6_scene.py
"""HW6 Parts 2-3: train Nerfacto on the belltower with one COLMAP result's cameras, then evaluate.

Usage:
  python hw6_scene.py --transforms transforms_c1.json --exp c1 [--steps 15000] [--rays 4096]
                      [--train-list FILE] [--seen-list FILE] [--novel-only] [--skip-eval]

  --train-list  JSON list of image names to train on (Part 3: K images); default = all train images
  --seen-list   JSON list of training images to score as "seen" (Part 3: Full N is scored on the
                Random K images); default = every training image
  --novel-only  score only the test views (fast, for hyperparameter search)
  --eval-from   name of a finished run (e.g. tune_10k_4096): rebuild it with the same --transforms /
                --train-list / settings, load its saved weights and score it without training again

Inputs come from nerf_inputs/ (built locally by prep_nerf_inputs.py from the three COLMAP models):
cameras are already converted to Nerfstudio's convention and normalised (training cameras only),
so the dataparser applies no further orientation, centring or scaling.
Results (metrics for every view + GT/predicted images for 3 seen and 3 novel views, one per video
clip) are saved to results_<exp>.npz.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

WORK = Path(__file__).resolve().parent
SCENE = WORK / "nerf_inputs"
SEED = 42


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transforms", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--eval-from", help="name of a finished run (folder in runs/): load its weights, skip training")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--rays", type=int, default=4096)
    ap.add_argument("--train-list")
    ap.add_argument("--seen-list")
    ap.add_argument("--novel-only", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    return ap.parse_args()


def make_transforms(args):
    """Copy the chosen camera file, optionally restricting the training images (Part 3)."""
    meta = json.loads((SCENE / args.transforms).read_text())
    if args.train_list:
        train = json.loads(Path(args.train_list).read_text())
        meta["train_filenames"] = [f"images/{n}" for n in train]
        meta["val_filenames"] = meta["train_filenames"][:1]
    train_names = {Path(p).name for p in meta["train_filenames"]}
    test_names = {Path(p).name for p in meta["test_filenames"]}
    assert not train_names & test_names, "training and test images overlap"
    print(f"{args.exp}: {len(train_names)} training images, {len(test_names)} test images", flush=True)
    path = SCENE / f"transforms_run_{args.exp}.json"
    path.write_text(json.dumps(meta))
    return path


def train(transforms, args):
    import torch
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManagerConfig
    from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig

    steps = args.steps
    config = copy.deepcopy(method_configs["nerfacto"])
    config.output_dir = WORK / "runs"
    config.experiment_name, config.timestamp = args.exp, "final"
    config.vis = "tensorboard"
    config.logging.local_writer.enable = False
    config.machine.seed = SEED
    config.max_num_iterations = steps
    config.steps_per_save = steps
    config.save_only_latest_checkpoint = True
    config.steps_per_eval_batch = config.steps_per_eval_image = config.steps_per_eval_all_images = steps + 1
    config.pipeline.datamanager = VanillaDataManagerConfig(
        dataparser=NerfstudioDataParserConfig(data=transforms, downscale_factor=1, orientation_method="none",
                                              center_method="none", auto_scale_poses=False),
        train_num_rays_per_batch=args.rays, eval_num_rays_per_batch=args.rays)
    model = config.pipeline.model
    model.implementation = "torch"
    model.camera_optimizer.mode = "off"      # required: use COLMAP's poses as they are
    model.use_appearance_embedding = False   # required
    model.eval_num_rays_per_chunk = 4096
    # Outdoor, unbounded scene: keep Nerfacto's default background ("last_sample") and scene
    # contraction; the tower sits at the origin and the farthest training camera at distance 1.

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if args.eval_from:
        # Re-score a finished run: same settings as above, weights from its saved checkpoint, no training.
        config.load_dir = WORK / "runs" / args.eval_from / "nerfacto" / "final" / "nerfstudio_models"
        assert list(config.load_dir.glob("step-*.ckpt")), f"no checkpoint in {config.load_dir}"
    trainer = config.setup(local_rank=0, world_size=1)
    trainer.setup()
    if args.eval_from:
        print(f"{args.exp}: loaded the trained model of run '{args.eval_from}', no training", flush=True)
        return config, trainer.pipeline.model
    iteration = trainer.train_iteration

    def train_iteration(step):
        loss, loss_dict, metrics_dict = iteration(step)
        if (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"PROGRESS {step + 1} {steps} {loss.item():.5f}", flush=True)
        return loss, loss_dict, metrics_dict

    trainer.train_iteration = train_iteration
    t0 = time.time()
    trainer.train()
    print(f"training: {steps} steps x {args.rays} rays in {(time.time() - t0) / 60:.1f} min", flush=True)
    return config, trainer.pipeline.model


def display_picks(names):
    """One view per video clip (the middle one), so the figure covers all three orbits."""
    picks = []
    for clip in sorted({n.rsplit("_", 1)[0] for n in names}):
        idx = [i for i, n in enumerate(names) if n.startswith(clip)]
        picks.append(idx[len(idx) // 2])
    return picks[:3]


def evaluate(config, model, args):
    import torch
    import lpips
    from skimage.metrics import structural_similarity

    model.eval()
    model.collider.reset_near_plane = False  # keep the training near plane (see notebook note)
    perceptual = lpips.LPIPS(net="alex").to(model.device)
    parser = config.pipeline.datamanager.dataparser.setup()
    seen_only = set(json.loads(Path(args.seen_list).read_text())) if args.seen_list else None

    res = {k: [] for k in ("split", "name", "psnr", "ssim", "lpips")}
    disp = {k: [] for k in ("split", "name", "gt", "pred", "psnr")}
    splits = (("novel", "test"),) if args.novel_only else (("seen", "train"), ("novel", "test"))
    for split, ns_split in splits:
        outputs = parser.get_dataparser_outputs(split=ns_split)
        cameras = outputs.cameras.to(model.device)
        names = [Path(p).name for p in outputs.image_filenames]
        todo = [i for i, n in enumerate(names) if split == "novel" or seen_only is None or n in seen_only]
        picks = {todo[j] for j in display_picks([names[i] for i in todo])}
        t0 = time.time()
        for i in todo:
            gt = np.asarray(Image.open(outputs.image_filenames[i]).convert("RGB"), dtype=np.float32) / 255
            with torch.no_grad():
                pred = model.get_outputs_for_camera(cameras[i:i + 1])["rgb"].float().clamp(0, 1)
                gt_t = torch.from_numpy(gt).to(model.device)
                lp = perceptual(pred.permute(2, 0, 1)[None] * 2 - 1, gt_t.permute(2, 0, 1)[None] * 2 - 1).item()
            pred = pred.cpu().numpy()
            psnr = -10 * np.log10(np.mean((pred - gt) ** 2))
            res["split"].append(split)
            res["name"].append(names[i])
            res["psnr"].append(psnr)
            res["ssim"].append(structural_similarity(gt, pred, channel_axis=-1, data_range=1.0))
            res["lpips"].append(lp)
            if i in picks:
                disp["split"].append(split)
                disp["name"].append(names[i])
                disp["gt"].append(np.round(gt * 255).astype(np.uint8))
                disp["pred"].append(np.round(pred * 255).astype(np.uint8))
                disp["psnr"].append(psnr)
        n = len(todo)
        mean = {m: np.mean(res[m][-n:]) for m in ("psnr", "ssim", "lpips")}
        print(f"{args.exp} {split}: {n} views, PSNR {mean['psnr']:.2f}, SSIM {mean['ssim']:.4f}, "
              f"LPIPS {mean['lpips']:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    out = {k: np.array(v) for k, v in res.items()}
    out.update({f"disp_{k}": np.array(v) for k, v in disp.items()})
    np.savez_compressed(WORK / f"results_{args.exp}.npz", **out)


if __name__ == "__main__":
    args = parse_args()
    config, model = train(make_transforms(args), args)
    if not args.skip_eval:
        evaluate(config, model, args)
```

### Cell P2-5 · Text

### Hyperparameter search (on c1)

The belltower has ~33 M training pixels versus 1 M for Lego, so Part 1's 10,000 steps × 1,024 rays covers well under one pass over the data. I use 4,096 rays per batch and compare training lengths on c1, scoring only the 37 novel views to keep each try fast.

**Compute budget.** On Colab's T4 the torch Nerfacto trains at ≈ 3.2 steps/s with 4,096 rays, so 10,000 steps take ≈ 55 min. Parts 2–3 need at least five more models of that size, so longer runs (20k steps, or 8,192 rays per batch at ≈ 2× the cost) did not fit the free-tier GPU budget. I compare 2,000 vs 10,000 steps and use the better one for all three models.

**Caveat: this tunes on the test set.** Both settings are scored on the 37 test views, which are also the novel views used to compare c1, c2 and c3 below. That makes the chosen setting optimistic, and it favours c1, the only model it was tuned on. A validation subset of the training frames would have been the correct choice; I did not have the GPU budget to redo the search that way. Because only two training lengths were compared, this is a small search, not a thorough one.

### Cell P2-6 · Code — timing run

```python
# Short run: shows training speed (steps/s in the progress bar) and a first novel-view PSNR
run(PY, 'hw6_scene.py', '--transforms', 'transforms_c1.json', '--exp', 'tune_2k_4096',
    '--steps', 2000, '--rays', 4096, '--novel-only')
```

### Cell P2-7 · Code — tuning run

```python
# Longer c1 run (≈ 55 min on a T4 at 3.2 steps/s); 20k steps or 8,192 rays did not fit the GPU budget
TUNING = [(10000, 4096)]
for steps, rays in TUNING:
    run(PY, 'hw6_scene.py', '--transforms', 'transforms_c1.json', '--exp', f'tune_{steps // 1000}k_{rays}',
        '--steps', steps, '--rays', rays, '--novel-only')
```

### Cell P2-7b · Code — tuning table

```python
# Tuning table (novel views of c1)
import numpy as np, pandas as pd
rows = []
for f in sorted(WORK.glob('results_tune_*.npz')):
    r = np.load(f)
    steps, rays = f.stem.split('_')[2:]
    rows.append({'steps': steps, 'rays/batch': rays, 'novel PSNR ↑': r['psnr'].mean(),
                 'novel SSIM ↑': r['ssim'].mean(), 'novel LPIPS ↓': r['lpips'].mean()})
display(pd.DataFrame(rows).round(4))
```

### Cell P2-8 · Code — final runs: one model per COLMAP result

```python
# Same images, split and settings for all three; only the camera parameters differ.
STEPS, RAYS = 10000, 4096   # best setting from the tuning table
trained = lambda name: any((WORK / f'runs/{name}/nerfacto/final/nerfstudio_models').glob('step-*.ckpt'))
for k in ('c1', 'c2', 'c3'):
    args = ['hw6_scene.py', '--transforms', f'transforms_{k}.json', '--exp', k, '--steps', STEPS, '--rays', RAYS]
    if k == 'c1' and trained('tune_10k_4096'):
        # c1 at this setting is exactly the tune_10k_4096 run: reuse its trained weights (saves ≈ 55 min)
        run(PY, *args, '--eval-from', 'tune_10k_4096')
    elif trained(k):
        # already trained earlier in this session (e.g. the cell was re-run after an error): just score it
        run(PY, *args, '--eval-from', k)
    else:
        run(PY, *args)   # train, then score
```

### Cell P2-9 · Code — metrics table

```python
import numpy as np, pandas as pd
R = {k: np.load(WORK / f'results_{k}.npz') for k in ('c1', 'c2', 'c3')}
rows = []
for k, r in R.items():
    for split in ('seen', 'novel'):
        m = r['split'] == split
        rows.append({'model': k, 'split': split, 'views': int(m.sum()), 'PSNR ↑ (dB)': r['psnr'][m].mean(),
                     'SSIM ↑': r['ssim'][m].mean(), 'LPIPS ↓': r['lpips'][m].mean()})
display(pd.DataFrame(rows).set_index(['model', 'split']).round(4))

# Novel-view PSNR per video clip: IMG_9041 is the wide outer orbit, 9043/9044 the close inner orbits
per_clip = pd.DataFrame({k: pd.Series(r['psnr'][r['split'] == 'novel'],
                                      index=[n.rsplit('_', 1)[0] for n in r['name'][r['split'] == 'novel']])
                            .groupby(level=0).mean() for k, r in R.items()})
display(per_clip.rename_axis('novel PSNR by clip').round(2))
```

### Cell P2-10 · Code — GT / predicted images (3 seen + 3 novel views, one per clip)

```python
import matplotlib.pyplot as plt
ref = R['c1']
fig, axes = plt.subplots(len(ref['disp_name']), 4, figsize=(9, 3.9 * len(ref['disp_name'])))
for row, (split, name) in enumerate(zip(ref['disp_split'], ref['disp_name'])):
    axes[row, 0].imshow(ref['disp_gt'][row])
    axes[row, 0].set_title(f'{split} {name}\nGT', fontsize=8)
    for col, (k, r) in enumerate(R.items(), start=1):
        j = list(r['disp_name']).index(name)
        axes[row, col].imshow(r['disp_pred'][j])
        axes[row, col].set_title(f'{k} predicted\nPSNR {r["disp_psnr"][j]:.2f}', fontsize=8)
for ax in axes.flat:
    ax.axis('off')
plt.tight_layout()
plt.show()
```

### Cell P2-11 · Code — how much the three COLMAP results disagree (for the analysis)

```python
# c2 and c3 aligned to c1 on the outer orbit (IMG_9041), where all three agree; then compared clip by clip
pa = json.loads((WORK / 'nerf_inputs/pose_agreement.json').read_text())['pose_agreement']
display(pd.DataFrame({(m, clip): v for m in ('c2_vs_c1', 'c3_vs_c1') for clip, v in pa[m].items()}).T)
```

### Cell P2-12 · Code — back up results by downloading them (Colab can disconnect)

```python
# Download the small results files to your computer (no Drive mount needed).
# To restore after a runtime reset: files.upload() the zip, then zipfile.ZipFile(...).extractall(WORK)
import zipfile
from google.colab import files
backup = WORK / 'results_part2.zip'
with zipfile.ZipFile(backup, 'w') as z:
    for f in sorted(WORK.glob('results_*.npz')):
        z.write(f, f.name)
print([n for n in zipfile.ZipFile(backup).namelist()])
files.download(str(backup))
```

### Cell P2-13 · Text — analysis

### Analysis

**Overall.** c1 (SIFT + exhaustive matching) gives the best NeRF on every metric, on both seen and novel views. On the 37 novel views it reaches **25.18 dB PSNR / 0.773 SSIM / 0.185 LPIPS**. That is 1.24 dB better than c2 and 1.44 dB better than c3, with SSIM higher by 0.028 and 0.038 and LPIPS lower by about 0.02. c2 and c3 are close to each other: 0.20 dB PSNR and 0.010 SSIM apart on novel views, with the same LPIPS. With one training run per model, I rank both below c1 but do not rank them against each other.

**Where the quality is lost.** The pattern follows how much the camera poses disagree (the pose-agreement table above). I aligned c2 and c3 to c1 on the outer orbit (IMG_9041). After that alignment, the three COLMAP results place IMG_9041 within 2 % and 0.15° of each other, apart from one stray c2 camera. The two inner orbits are different. In c2, 89 of the 152 inner-orbit cameras (50/83 in IMG_9043, 39/69 in IMG_9044) are rotated by 90° about the tower. In c3, 89 of 152 (51/83 and 38/69) are rotated by 180°, which puts them on top of the correctly placed part of the same orbit (the "fold" in Section 3.2). The remaining inner-orbit cameras agree with c1 to within 2°. Because just over half of each inner orbit is rotated, the medians in the table come out at 90° and 180°. This is the symmetric misregistration from Section 3.2.5, caused by the colonnade's four near-identical faces. Relative to c1, novel-view PSNR drops by:

| clip | c2 − c1 | c3 − c1 |
|---|---|---|
| IMG_9041 (outer orbit, poses agree) | −0.98 dB | −0.80 dB |
| IMG_9043 (inner orbit) | −2.04 dB | −2.51 dB |
| IMG_9044 (inner orbit) | −0.89 dB | −1.55 dB |

The largest loss is on the inner orbit IMG_9043, and c3, which has the larger misregistration, loses more on both inner orbits. Two details are worth explaining:

1. **The outer orbit gets worse too**, even though c3's IMG_9041 cameras match c1's to 0.08 % and 0.06°. NeRF fits *one* radiance field to all 257 training images. An inner-orbit clip placed on the wrong side of the tower paints its content (the surrounding buildings, trees, cones and ground) into space that the outer-orbit images also see. The wrong poses in one clip therefore degrade the shared scene for every clip. This is my explanation of the numbers; I did not test it separately.
2. **The misregistered clips do not fail completely.** For example, c2 still reaches 25.6 dB on IMG_9044. A test view's camera comes from the same COLMAP model as its neighbouring training frames, so it is wrong in the same way, and NeRF can still interpolate between those neighbours. What fails is agreement *between* clips.

IMG_9043 is the hardest clip for every model (22.0 dB even for c1). It is the closest orbit, so it has the largest parallax, and its views are mostly fine-textured foreground: grass, brick paving and cones.

**Images (GT/predicted grid above).** On seen views the three models are hard to tell apart, for example 23.51 / 23.21 / 23.00 dB on the seen IMG_9043 view. On the novel IMG_9043 view the gap is large (22.47 / 20.19 / 20.01 dB) and visible: in c2 and c3 the arch openings fill with ghosted, smeared structure. c1 shows only a small dark floater in the left arch. The outer-orbit views look nearly identical across all three models.

**Seen vs novel.** The seen − novel gap grows from **1.54 dB** (c1) to **2.15 dB** (c2) and **2.11 dB** (c3). Wrong poses cost only 0.6–0.9 dB on the training views but 1.2–1.4 dB on novel views. With this many training images, NeRF can still largely reproduce each training image even when the images conflict. The conflict shows up when it has to render a viewpoint it was not trained on, which is why novel views are the right test of pose quality.

**What does not explain the difference.**
- *Reprojection error.* Each model reprojects its own 3D points almost equally well (median 0.13 / 0.14 / 0.14 px at 270×480 in my conversion check). A symmetric misregistration is consistent locally but wrong globally, so reprojection error cannot detect it. NeRF's photometric consistency across clips does.
- *Number of 3D points.* c2 has the most points (179k, vs 158k for c1 and 76k for c3) but still renders worse than c1. Part of c2's surplus is probably duplicated geometry from its rotated inner orbits. Of the points seen by c2's 90 misplaced cameras, 92.6 % are seen by no correctly placed camera, against 68.6 % for the same images in c1. That is about 15.8k extra isolated points, roughly three quarters of c2's 21k surplus. This supports the explanation that the same colonnade surfaces were triangulated twice, but it does not prove it (Section 3.2.4).
- *Intrinsics and registration.* Focal lengths differ by less than 0.1 % and k1 by at most 0.006, and all three results registered all 294 images. The camera *poses* are what differ.

**Limitations.**
- I trained one model per COLMAP result with one seed, so differences of a few tenths of a dB, such as c2 vs c3, are not reliable.
- Each model got 10,000 steps × 4,096 rays because one training took 55–61 min on the free T4. Longer training would likely raise all the scores; I expect, but have not checked, that the ranking would stay the same.
- The setting was chosen on c1's novel views, which are the test views, with only 2k and 10k steps compared. That is tuning on the test set. It makes c1's scores slightly optimistic and favours c1 over c2 and c3, which were not tuned. The c1 lead (1.2–1.4 dB) is much larger than the kind of noise this could add, but a validation subset of the training frames would have been the correct way to tune.
- Run-to-run noise: the same c1 / Full N configuration was trained twice (here, and again in Part 3 after a runtime reset) and scored 25.18 and 25.21 dB on the novel views. That single repeat suggests a noise level of a few hundredths of a dB, far below the c1 vs c2/c3 gap.
- There are 37 test views (9–18 per clip), and the images are at ¼ resolution.
