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
