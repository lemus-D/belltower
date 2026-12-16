"""Fuse the 917 depth maps in spatial chunks that fit in RAM, then merge into dense/fused.ply (+ .vis).

Why: stereo_fusion without a cache loads every depth/normal map at once (~45 MB per image at 2000 px,
~40 GB total) and crashed; with --use_cache it ran single-threaded and thrashed (27 min on image 1).
Here cameras are split by recursive median cuts of their 3D centres into groups of <= CHUNK images;
each group is fused on its own (only its own images vote), then the PLYs are concatenated.
Re-running skips chunks whose PLY already exists. fusion.cfg is backed up and restored.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COLMAP = r"C:\Colmap\bin\colmap.exe"
DENSE = HERE / "dense"
CHUNKS = DENSE / "chunks"
CFG, FULL = DENSE / "stereo" / "fusion.cfg", DENSE / "stereo" / "fusion.full.cfg"
CHUNK = 70  # images per chunk: ~45 MB each + the sparse model must fit in ~5.5 GB free RAM


def camera_centres() -> dict[str, np.ndarray]:
    txt = DENSE / "sparse_txt"
    if not (txt / "images.txt").exists():
        txt.mkdir(exist_ok=True)
        subprocess.run([COLMAP, "model_converter", "--input_path", str(DENSE / "sparse"),
                        "--output_path", str(txt), "--output_type", "TXT"], check=True, capture_output=True)
    out, even = {}, True
    with open(txt / "images.txt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            if even:
                f = line.split()
                qw, qx, qy, qz, tx, ty, tz = map(float, f[1:8])
                R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                              [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                              [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
                out[f[9]] = -R.T @ np.array([tx, ty, tz])
            even = not even
    return out


def split(names: list[str], C: dict[str, np.ndarray]) -> list[list[str]]:
    if len(names) <= CHUNK:
        return [names]
    X = np.array([C[n] for n in names]); X -= X.mean(0)
    axis = np.linalg.svd(X, full_matrices=False)[2][0]
    order = np.argsort(X @ axis)
    half = len(names) // 2
    return split([names[i] for i in order[:half]], C) + split([names[i] for i in order[half:]], C)


def read_ply(p: Path) -> tuple[int, bytes, bytes]:
    data = p.read_bytes()
    end = data.index(b"end_header") + len(b"end_header")
    end += 2 if data[end:end + 2] == b"\r\n" else 1  # COLMAP on Windows writes CRLF header lines
    header = data[:end].decode("ascii")
    n = int(next(l for l in header.splitlines() if l.startswith("element vertex")).split()[2])
    return n, data[:end], data[end:]


def main() -> None:
    if not FULL.exists():
        shutil.copy2(CFG, FULL)
    dm = DENSE / "stereo" / "depth_maps"
    nm = DENSE / "stereo" / "normal_maps"
    # both maps needed: 2 frames got a geometric depth map but no normal map (PatchMatch crash) and crash fusion
    # (grouping uses every image with a depth map so finished chunks keep their meaning; the filter is per group)
    names = [n for n in FULL.read_text().split() if (dm / f"{n}.geometric.bin").exists()]
    C = camera_centres()
    names = [n for n in names if n in C]
    groups = [[n for n in g if (nm / f"{n}.geometric.bin").exists()] for g in split(names, C)]
    CHUNKS.mkdir(exist_ok=True)
    print(f"{len(names)} images with depth maps -> {len(groups)} chunks", flush=True)
    try:
        for k, g in enumerate(groups):
            ply = CHUNKS / f"fused_{k:02d}.ply"
            if ply.exists() and (CHUNKS / f"fused_{k:02d}.ply.vis").exists():
                continue
            CFG.write_text("\n".join(g) + "\n")
            with open(HERE / "log.txt", "a", encoding="utf-8") as fh:
                fh.write(f"\n$ colmap stereo_fusion (chunk {k}, {len(g)} images)\n"); fh.flush()
                rc = subprocess.run([COLMAP, "stereo_fusion", "--workspace_path", str(DENSE),
                                     "--workspace_format", "COLMAP", "--input_type", "geometric",
                                     "--output_path", str(ply), "--StereoFusion.min_num_pixels", "4",
                                     "--StereoFusion.max_image_size", "2000"],
                                    stdout=fh, stderr=subprocess.STDOUT).returncode
            n = read_ply(ply)[0] if ply.exists() else 0
            print(f"  chunk {k + 1}/{len(groups)}: {len(g)} images, {n:,} points (exit {rc})", flush=True)
            if not ply.exists() or not (CHUNKS / f"fused_{k:02d}.ply.vis").exists():
                sys.exit(f"chunk {k} produced no output, see log.txt")
    finally:
        shutil.copy2(FULL, CFG)

    # merge: concatenate vertex bodies (same binary layout) and visibility lists (global image indices)
    total, bodies, header = 0, [], b""
    vis_n, vis_bodies = 0, []
    for k in range(len(groups)):
        n, header, body = read_ply(CHUNKS / f"fused_{k:02d}.ply")
        total += n; bodies.append(body)
        v = (CHUNKS / f"fused_{k:02d}.ply.vis").read_bytes()
        vis_n += int(np.frombuffer(v[:8], "<u8")[0]); vis_bodies.append(v[8:])
    assert vis_n == total, (vis_n, total)
    lines = header.decode("ascii").splitlines(keepends=True)
    lines = [f"element vertex {total}\n" if l.startswith("element vertex") else l for l in lines]
    with open(DENSE / "fused.ply", "wb") as fh:
        fh.write("".join(lines).encode("ascii"))
        for b in bodies:
            fh.write(b)
    with open(DENSE / "fused.ply.vis", "wb") as fh:
        fh.write(np.uint64(total).tobytes())
        for b in vis_bodies:
            fh.write(b)
    print(f"merged fused.ply: {total:,} points", flush=True)

    sf = HERE / "stage"
    done = sf.read_text().split()
    if "fuse" not in done:
        sf.write_text(" ".join(done + ["fuse"]))
    subprocess.run([sys.executable, "-u", str(HERE / "run_recon.py")], check=True)


if __name__ == "__main__":
    main()
