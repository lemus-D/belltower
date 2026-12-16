"""Shared helpers: read COLMAP fused PLYs and find the tower's frame (centre on the axis, up vector, orbit radius)
from the video camera centres, which circle the tower."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
               ("r", "u1"), ("g", "u1"), ("b", "u1")])


def read_fused(p: Path) -> np.ndarray:
    data = p.read_bytes()
    end = data.index(b"end_header") + len(b"end_header"); end += 2 if data[end:end + 2] == b"\r\n" else 1
    return np.frombuffer(data, PT, offset=end)


def write_fused(p: Path, v: np.ndarray) -> None:
    hdr = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(v) +
           "".join(f"property float {k}\n" for k in ("x", "y", "z", "nx", "ny", "nz")) +
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(p, "wb") as fh:
        fh.write(hdr.encode("ascii")); fh.write(np.ascontiguousarray(v, PT).tobytes())


def quat_R(qw, qx, qy, qz):
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def tower_frame(images_txt: Path = HERE / "dense" / "sparse_txt" / "images.txt"):
    """Returns centre (3,), up (3,), orbit radius. Up = normal of the plane fitted to the video camera centres,
    signed against the cameras' image-down axis."""
    C, down, even = [], [], True
    for line in open(images_txt, encoding="utf-8"):
        if line.startswith("#"):
            continue
        if even:
            f = line.split()
            if f[9].startswith("IMG_"):
                R = quat_R(*map(float, f[1:5]))
                C.append(-R.T @ np.array(list(map(float, f[5:8])))); down.append(R[1])
        even = not even
    C = np.array(C); centre = C.mean(0)
    up = np.linalg.svd(C - centre)[2][2]
    if up @ np.mean(down, 0) > 0:
        up = -up
    d = C - centre
    rad = np.linalg.norm(d - np.outer(d @ up, up), axis=1).mean()
    return centre, up, rad


def cyl(P: np.ndarray, centre, up):
    """Height along up and horizontal distance from the axis through centre."""
    Q = P - centre
    h = Q @ up
    return h, np.linalg.norm(Q - np.outer(h, up), axis=1)
