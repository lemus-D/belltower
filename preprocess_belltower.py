"""
Belltower video -> COLMAP / NeRF image dataset.

Input : iPhone 14 clips (4K, 60 fps, HEVC 10-bit HDR/HLG, rotated portrait).
Output: dataset/
          images/<clip>_f<frame>.jpg   selected, tone-mapped SDR frames (sorted = capture order)
          frames.csv                   per-candidate metrics + which frames were kept
          summary.json                 settings and per-clip stats
          selection.png                sharpness / motion curves with the picks marked
          belltower_dataset.mp4        the selected frames as a video (for the HW upload)

Algorithm
---------
Pass 1 - analysis (fast, grayscale, 720 px wide, every `stride`-th frame):
  1. Sharpness  : variance of the Laplacian. Raw values depend on scene content
                  (sky vs. brick), so each frame is scored *relative* to the rolling
                  median of its +-1 s neighbourhood. Frames below `min_rel_sharp`
                  of their neighbourhood are rejected as motion-blurred.
  2. Exposure   : reject frames whose mean luma is very dark/bright or that are
                  heavily clipped (e.g. pointing at the sun).
  3. View change: sparse KLT optical flow between consecutive candidates
                  (forward-backward checked); median displacement / image diagonal.
                  Integrating it gives a cumulative "how far has the view moved" curve.
                  Phase correlation is the fallback when too few corners track.

Selection - motion-uniform, sharpest-in-bin:
  4. The image budget (`target`) is split across clips in proportion to each clip's
     total view change, so a long, slow walk doesn't get more frames than a short,
     fast one that covers more of the building.
  5. Each clip's cumulative-motion curve is cut into equal-motion bins; the sharpest
     valid frame in each bin is kept. Standing still adds no motion, so pauses
     collapse to (at most) one frame and near-duplicates never get picked, while
     fast sweeps get frames packed densely enough to keep overlap for matching.
  6. Every consecutive pair of picks is reported with its view change; large gaps
     (low overlap -> likely to break SfM) are flagged.

Pass 2 - export:
  7. ffmpeg decodes again and keeps only the chosen frame numbers, tone-maps
     HLG/BT.2020 -> SDR/BT.709 (zscale + Hable; without this, colours come out
     washed out), resizes to `long_side`, and writes high-quality JPEGs.

Usage:  python preprocess_belltower.py                     (all *.MOV next to this script)
        python preprocess_belltower.py --target 250 --long-side 3840
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent

TONEMAP = (
    "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
    "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)


# --------------------------------------------------------------------------- probing
@dataclass
class ClipInfo:
    path: Path
    name: str
    width: int          # display width (after rotation)
    height: int
    fps: float
    n_frames: int
    duration: float
    hdr: bool


def probe(path: Path) -> ClipInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames,duration,color_transfer:"
         "stream_side_data=rotation", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    fps = num / den
    dur = float(s.get("duration", 0))
    n = int(s.get("nb_frames") or round(dur * fps))
    hdr = s.get("color_transfer") in ("arib-std-b67", "smpte2084")
    return ClipInfo(path, path.stem, w, h, fps, n, dur, hdr)


# --------------------------------------------------------------------------- pass 1
@dataclass
class ClipAnalysis:
    info: ClipInfo
    frame_idx: np.ndarray = field(default=None)   # source frame numbers of candidates
    sharp: np.ndarray = field(default=None)       # Laplacian variance
    sharp_rel: np.ndarray = field(default=None)   # sharpness / local median
    luma: np.ndarray = field(default=None)
    clipped: np.ndarray = field(default=None)     # fraction of near-white pixels
    motion: np.ndarray = field(default=None)      # view change from previous candidate
    valid: np.ndarray = field(default=None)
    reject_reason: list = field(default=None)
    seconds: float = 0.0


def _view_change(prev: np.ndarray, cur: np.ndarray, diag: float) -> float:
    """Median feature displacement between two small gray frames, / image diagonal."""
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01,
                                  minDistance=8, blockSize=7)
    if pts is not None and len(pts) >= 20:
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=4)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None, winSize=(21, 21), maxLevel=4)
        fb = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        if ok.sum() >= 15:
            d = np.linalg.norm((nxt - pts).reshape(-1, 2)[ok], axis=1)
            return float(np.median(d)) / diag
    # Fallback: global translation by phase correlation.
    (dx, dy), _ = cv2.phaseCorrelate(prev.astype(np.float32), cur.astype(np.float32))
    return math.hypot(dx, dy) / diag


def analyze(info: ClipInfo, stride: int, aw: int, trim: float, log) -> ClipAnalysis:
    t0 = time.time()
    ah = int(round(info.height * aw / info.width / 2)) * 2
    fw, fh = aw // 2, ah // 2                   # flow runs at half the analysis size
    diag = math.hypot(fw, fh)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda",
           "-i", str(info.path),
           "-vf", f"select='not(mod(n\\,{stride}))',scale={aw}:{ah}:flags=area,format=gray",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=aw * ah * 8)
    fsize = aw * ah
    idx, sharp, luma, clip, motion = [], [], [], [], []
    prev_small = None
    k = 0
    while True:
        buf = proc.stdout.read(fsize)
        if len(buf) < fsize:
            break
        g = np.frombuffer(buf, np.uint8).reshape(ah, aw)
        small = cv2.resize(g, (fw, fh), interpolation=cv2.INTER_AREA)
        idx.append(k * stride)
        sharp.append(cv2.Laplacian(g, cv2.CV_32F, ksize=3).var())
        luma.append(float(g.mean()))
        clip.append(float((g >= 250).mean()))
        motion.append(0.0 if prev_small is None else _view_change(prev_small, small, diag))
        prev_small = small
        k += 1
        if k % 1000 == 0:
            log(f"  {info.name}: analysed {k * stride}/{info.n_frames} frames")
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {info.path}")

    a = ClipAnalysis(info)
    a.frame_idx = np.array(idx)
    a.sharp = np.array(sharp, np.float64)
    a.luma = np.array(luma)
    a.clipped = np.array(clip)
    a.motion = np.array(motion)
    a.seconds = time.time() - t0
    return a


def score(a: ClipAnalysis, stride: int, min_rel_sharp: float, trim: float) -> None:
    fps_c = a.info.fps / stride
    half = max(1, int(round(fps_c)))            # +-1 s window
    n = len(a.sharp)
    med = np.empty(n)
    for i in range(n):
        med[i] = np.median(a.sharp[max(0, i - half): i + half + 1])
    a.sharp_rel = a.sharp / np.maximum(med, 1e-6)

    t = a.frame_idx / a.info.fps
    reasons = []
    for i in range(n):
        r = ""
        if t[i] < trim or t[i] > a.info.duration - trim:
            r = "trimmed (start/stop shake)"
        elif a.sharp_rel[i] < min_rel_sharp:
            r = "blurry"
        elif a.luma[i] < 25 or a.luma[i] > 235:
            r = "bad exposure"
        elif a.clipped[i] > 0.35:
            r = "clipped highlights"
        reasons.append(r)
    a.reject_reason = reasons
    a.valid = np.array([r == "" for r in reasons])


# --------------------------------------------------------------------------- selection
def allocate(analyses: list[ClipAnalysis], target: int, min_per_clip: int) -> list[int]:
    totals = np.array([a.motion[a.valid].sum() if a.valid.any() else 0.0 for a in analyses])
    share = totals / max(totals.sum(), 1e-9) * target
    alloc = np.maximum(np.floor(share).astype(int), min_per_clip)
    # hand leftover images to the clips with the largest fractional remainder
    while alloc.sum() < target:
        alloc[np.argmax(share - alloc)] += 1
    while alloc.sum() > target and (alloc > min_per_clip).any():
        j = np.argmax(np.where(alloc > min_per_clip, alloc - share, -np.inf))
        alloc[j] -= 1
    return alloc.tolist()


def select(a: ClipAnalysis, n_pick: int) -> np.ndarray:
    """Equal-motion bins over the cumulative view-change curve; sharpest valid frame per bin."""
    cum = np.cumsum(a.motion)
    lo, hi = cum[a.valid].min(), cum[a.valid].max()
    edges = np.linspace(lo, hi, n_pick + 1)
    picks = []
    for b in range(n_pick):
        in_bin = (cum >= edges[b]) & ((cum < edges[b + 1]) if b < n_pick - 1 else (cum <= edges[b + 1]))
        cand = np.flatnonzero(in_bin & a.valid)
        if len(cand) == 0:
            continue                         # bin swallowed by one fast, blurry sweep
        picks.append(cand[np.argmax(a.sharp_rel[cand] * np.sqrt(a.sharp[cand]))])
    return np.unique(np.array(picks, int))


# --------------------------------------------------------------------------- pass 2
def export(info: ClipInfo, frames: list[int], out_dir: Path, long_side: int, quality: int,
           log) -> list[str]:
    if info.height >= info.width:
        size = f"-2:{min(long_side, info.height)}"
    else:
        size = f"{min(long_side, info.width)}:-2"
    # ffmpeg's expression parser fails on a long left-deep a+b+c+... chain,
    # so build a balanced tree: depth log2(len) instead of len.
    def bal(xs):
        if len(xs) == 1:
            return f"eq(n\\,{xs[0]})"
        m = len(xs) // 2
        return f"({bal(xs[:m])}+{bal(xs[m:])})"
    expr = bal(sorted(frames))
    chain = f"select='{expr}'," + (TONEMAP + "," if info.hdr else "") + f"scale={size}:flags=lanczos"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        script = td / "vf.txt"
        script.write_text(chain, encoding="utf-8")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-hwaccel", "cuda",
               "-i", str(info.path), "-/vf", str(script), "-fps_mode", "passthrough",
               "-q:v", str(quality), str(td / "%06d.jpg")]
        subprocess.run(cmd, check=True)
        got = sorted(td.glob("*.jpg"))
        if len(got) != len(frames):
            raise RuntimeError(f"{info.name}: expected {len(frames)} frames, ffmpeg wrote {len(got)}")
        names = []
        for f, src in zip(sorted(frames), got):
            name = f"{info.name}_f{f:05d}.jpg"
            shutil.move(str(src), out_dir / name)
            names.append(name)
    log(f"  {info.name}: wrote {len(names)} images")
    return names


# --------------------------------------------------------------------------- reporting
def plot(analyses, picks, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(len(analyses), 1, figsize=(14, 3.6 * len(analyses)), squeeze=False)
    for ax, a, p in zip(axes[:, 0], analyses, picks):
        t = a.frame_idx / a.info.fps
        ax.plot(t, a.sharp_rel, lw=0.6, color="0.6", label="relative sharpness")
        ax.plot(t[~a.valid], a.sharp_rel[~a.valid], ".", ms=2, color="tab:red", label="rejected")
        ax.plot(t[p], a.sharp_rel[p], "|", ms=12, color="tab:blue", label="selected")
        ax2 = ax.twinx()
        ax2.plot(t, np.cumsum(a.motion), color="tab:green", lw=1.2, label="cumulative view change")
        ax.set_title(f"{a.info.name}: {len(p)} frames selected")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("sharpness / local median")
        ax2.set_ylabel("cum. view change (image diagonals)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def make_video(img_dir: Path, path: Path, fps: int) -> None:
    lst = path.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.as_posix()}'\nduration {1 / fps:.4f}\n"
                           for p in sorted(img_dir.glob("*.jpg"))), encoding="utf-8")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-vf", "scale=-2:1080:flags=lanczos,format=yuv420p",
                    "-c:v", "libx264", "-crf", "18", "-r", str(fps), str(path)], check=True)
    lst.unlink()


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", type=Path, help="input clips (default: *.MOV next to this script)")
    ap.add_argument("--out", type=Path, default=HERE / "dataset")
    ap.add_argument("--target", type=int, default=300, help="total images to keep (HW needs >= 150)")
    ap.add_argument("--min-per-clip", type=int, default=40)
    ap.add_argument("--stride", type=int, default=2, help="analyse every Nth frame (2 -> 30 fps candidates)")
    ap.add_argument("--analysis-width", type=int, default=720)
    ap.add_argument("--min-rel-sharp", type=float, default=0.75,
                    help="reject frames sharper than less than this fraction of their +-1 s neighbourhood")
    ap.add_argument("--trim", type=float, default=0.75, help="seconds ignored at the start/end of each clip")
    ap.add_argument("--long-side", type=int, default=1920, help="output long side in px (3840 = native)")
    ap.add_argument("--jpeg-q", type=int, default=2, help="ffmpeg JPEG quality, 2 = best")
    ap.add_argument("--video-fps", type=int, default=10, help="fps of the dataset preview mp4")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    log = lambda m: print(m, flush=True)
    videos = args.videos or sorted(HERE.glob("*.MOV")) + sorted(HERE.glob("*.mp4"))
    if not videos:
        sys.exit("no input videos found")

    img_dir = args.out / "images"
    if img_dir.exists() and any(img_dir.iterdir()):
        if not args.overwrite:
            sys.exit(f"{img_dir} is not empty; pass --overwrite to replace it")
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    infos = [probe(v) for v in videos]
    for i in infos:
        log(f"{i.name}: {i.width}x{i.height} @ {i.fps:.0f} fps, {i.duration:.0f} s, "
            f"{i.n_frames} frames, {'HDR' if i.hdr else 'SDR'}")

    # Pass 1 - one decoder per clip, run concurrently (NVDEC + OpenCV release the GIL).
    log("Pass 1: analysing sharpness, exposure and view change ...")
    t0 = time.time()
    cache_dir = args.out / ".analysis_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def cached_analyze(i: ClipInfo) -> ClipAnalysis:
        st = i.path.stat()
        key = cache_dir / f"{i.name}_{st.st_size}_{int(st.st_mtime)}_s{args.stride}_w{args.analysis_width}.npz"
        if key.exists():
            z = np.load(key)
            log(f"  {i.name}: using cached analysis")
            return ClipAnalysis(i, z["frame_idx"], z["sharp"], None, z["luma"], z["clipped"], z["motion"],
                                seconds=float(z["seconds"]))
        a = analyze(i, args.stride, args.analysis_width, args.trim, log)
        np.savez(key, frame_idx=a.frame_idx, sharp=a.sharp, luma=a.luma, clipped=a.clipped,
                 motion=a.motion, seconds=a.seconds)
        return a

    with ThreadPoolExecutor(max_workers=len(infos)) as ex:
        analyses = list(ex.map(cached_analyze, infos))
    for a in analyses:
        score(a, args.stride, args.min_rel_sharp, args.trim)
    log(f"Pass 1 done in {time.time() - t0:.0f} s")

    alloc = allocate(analyses, args.target, args.min_per_clip)
    picks = [select(a, n) for a, n in zip(analyses, alloc)]

    # Pass 2
    log("Pass 2: tone-mapping and exporting selected frames ...")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(infos)) as ex:
        names = list(ex.map(lambda ap_: export(ap_[0].info, ap_[0].frame_idx[ap_[1]].tolist(), img_dir,
                                               args.long_side, args.jpeg_q, log),
                            zip(analyses, picks)))
    log(f"Pass 2 done in {time.time() - t0:.0f} s")

    # Reports
    summary = {"settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                            if k != "videos"},
               "clips": []}
    with open(args.out / "frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "frame", "time_s", "sharpness", "sharp_rel", "luma", "clipped_frac",
                    "view_change", "cum_view_change", "rejected_because", "selected", "image"])
        for a, p, nm in zip(analyses, picks, names):
            cum = np.cumsum(a.motion)
            sel = dict(zip(p.tolist(), nm))
            for i in range(len(a.frame_idx)):
                w.writerow([a.info.name, int(a.frame_idx[i]), f"{a.frame_idx[i] / a.info.fps:.3f}",
                            f"{a.sharp[i]:.1f}", f"{a.sharp_rel[i]:.3f}", f"{a.luma[i]:.1f}",
                            f"{a.clipped[i]:.4f}", f"{a.motion[i]:.5f}", f"{cum[i]:.4f}",
                            a.reject_reason[i], int(i in sel), sel.get(i, "")])
            steps = np.diff(cum[p]) if len(p) > 1 else np.array([0.0])
            gaps = [(int(a.frame_idx[p[j]]), int(a.frame_idx[p[j + 1]]), round(float(s), 3))
                    for j, s in enumerate(steps) if s > 3 * np.median(steps)]
            rej = {r: a.reject_reason.count(r) for r in set(a.reject_reason) if r}
            summary["clips"].append({
                "clip": a.info.name, "duration_s": round(a.info.duration, 1),
                "candidates": len(a.frame_idx), "rejected": rej, "selected": len(p),
                "total_view_change_diagonals": round(float(cum[-1]), 2),
                "median_step_between_picks": round(float(np.median(steps)), 4),
                "max_step_between_picks": round(float(steps.max()), 4),
                "large_gaps(frame_a,frame_b,step)": gaps,
                "selected_sharp_rel_mean": round(float(a.sharp_rel[p].mean()), 3),
                "all_sharp_rel_mean": round(float(a.sharp_rel.mean()), 3),
                "analysis_seconds": round(a.seconds, 1)})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    if plot(analyses, picks, args.out / "selection.png"):
        log("wrote selection.png")
    else:
        log("matplotlib not installed - skipped selection.png")
    make_video(img_dir, args.out / "belltower_dataset.mp4", args.video_fps)

    total = sum(len(p) for p in picks)
    log(f"\nDone: {total} images in {img_dir}")
    for c in summary["clips"]:
        log(f"  {c['clip']}: {c['selected']} imgs from {c['candidates']} candidates, "
            f"rejected {c['rejected']}, median step {c['median_step_between_picks']}, "
            f"max step {c['max_step_between_picks']}, {len(c['large_gaps(frame_a,frame_b,step)'])} large gaps")


if __name__ == "__main__":
    main()
