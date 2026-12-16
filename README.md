# Bell Tower 3D Reconstruction

3D reconstructions of the **Morehead-Patterson Bell Tower** (UNC Chapel Hill) from three handheld iPhone videos, built four ways: COLMAP sparse models, NeRF (Nerfstudio Nerfacto), a Gaussian splat (gsplat), and an MVS mesh that we then cleaned up.

The project began as COMP 577 Homework 3 (COLMAP + NeRF) and was then extended into a full reconstruction of the whole tower.

**Download the models:** the splat, meshes, dense point cloud and orbit video are attached to the [v1.0 release](https://github.com/lemus-D/belltower/releases/tag/v1.0).

<p align="center">
  <img src="docs/images/splat_orbit.gif" alt="360° orbit rendered from the Gaussian splat" height="420">
  &nbsp;&nbsp;
  <img src="docs/images/clean_mesh_v5.png" alt="Clean mesh v5, coloured and shaded" height="420">
</p>

---

## 1. Capture and frame selection

We recorded three 4K/60 fps HDR orbits (iPhone 14, overcast afternoon): wide (286 s, a full 360°), mid-range (148 s) and close-up looking up (96 s).

[`preprocess_belltower.py`](preprocess_belltower.py) picks frames by **camera motion and sharpness**, not by taking every Nth frame:

- tone-maps HLG/BT.2020 to SDR (ffmpeg zscale + Hable) and resizes to 1080×1920
- scores every 2nd frame for sharpness (Laplacian variance relative to its ±1 s neighbourhood), exposure, and view change (KLT optical flow)
- drops blurred frames and the start/stop shake
- splits each clip into equal-motion bins and keeps the sharpest frame in each bin

Result: **294 frames** with about 8–9 % view change between neighbours.

![Dataset samples](docs/images/dataset_samples.jpg)

## 2. COLMAP: three sparse reconstructions

[`run_colmap.py`](run_colmap.py) runs three feature/matching configurations on the same 294 images. All three share one SIMPLE_RADIAL camera with a focal-length prior.

| Config | Features | Matching | Registered | 3D points | Mean track | Reproj. error |
|---|---|---|---|---|---|---|
| **c1** | SIFT (GPU) | exhaustive (43,071 pairs) | 294/294 | 157,949 | 6.0 | 0.60 px |
| **c2** | affine + DSP-SIFT | vocab tree (top 50) | 294/294 | 179,031 | 5.6 | 0.66 px |
| **c3** | ALIKED (learned) | exhaustive, mutual NN | 294/294 | 76,042 | 9.2 | 0.67 px |

All three register every image, but the top-down camera plots show they don't agree. The colonnade has four nearly identical faces. **c1** places all three orbits consistently around the tower. **c2** and **c3** rotate the inner orbits about 90° and 180° around it (a symmetric misregistration).

![Camera positions per config](docs/images/colmap_cameras_topdown.png)

Full table: [`colmap/results.md`](colmap/results.md). Write-up: [`report/pdf/PartA_COLMAP.pdf`](report/pdf/PartA_COLMAP.pdf).

## 3. NeRF (Nerfstudio Nerfacto)

[`prep_nerf_inputs.py`](prep_nerf_inputs.py) converts each COLMAP model into Nerfstudio `transforms.json` (OpenGL axes, normalised using the training cameras only). The Colab code is in [`colab/`](colab/) and the notebook with outputs is [`report/pdf/hw6_notebook_revised.ipynb`](report/pdf/hw6_notebook_revised.ipynb).

**Comparing the three COLMAP models.** Each model has 257 training and 37 test views and is trained for 10k steps with 4,096 rays per batch. Camera optimisation and the appearance embedding are off.

| Cameras from | Seen PSNR / SSIM / LPIPS | Novel PSNR / SSIM / LPIPS |
|---|---|---|
| **c1** SIFT + exhaustive | **26.72** / 0.798 / 0.171 | **25.18** / 0.773 / 0.185 |
| c2 DSP-SIFT + vocab tree | 26.08 / 0.776 / 0.189 | 23.94 / 0.745 / 0.205 |
| c3 ALIKED + exhaustive | 25.85 / 0.768 / 0.187 | 23.74 / 0.735 / 0.205 |

c1 wins on every metric. The losses track the misregistration: the biggest drops come on the inner orbits that c2 and c3 placed on the wrong side of the tower.

<p align="center"><img src="docs/images/nerf_colmap_compare.png" alt="NeRF GT vs predictions for c1/c2/c3" width="600"></p>

**Choosing training views (K = 30 of N = 257).** We wrote a selection algorithm that maximises coverage of the sparse 3D points and multi-view overlap while keeping the azimuth gaps small. On coverage it beats random selection: 54.6 % vs 42.7 % of points seen. On novel views both K-models are in the sparse-view failure regime (13.10 vs 13.05 dB, against 25.21 dB for Full N), so which 30 images you pick barely matters there.

<p align="center"><img src="docs/images/nerf_view_selection.png" alt="Full N vs Random K vs Algorithm K novel views" width="600"></p>

Write-up: [`report/pdf/HW6_NeRF.pdf`](report/pdf/HW6_NeRF.pdf).

## 4. Full reconstruction: 878 frames + outside photos

After the homework we rebuilt the tower at higher fidelity. We used **878 4K video frames** as the backbone and added **52 outside photos** to cover the spire, which the videos barely see. The photos came from Wikimedia Commons, Openverse and web image search, including telephoto and drone shots.

[`recon/run_recon.py`](recon/run_recon.py) runs a resumable pipeline: register the new photos into the frame model with a vocab tree → triangulate → global bundle adjustment → drop badly registered photos → undistort → PatchMatch stereo → fusion → Poisson mesh.

The laptop has 16 GB of RAM, so [`recon/fuse_chunks.py`](recon/fuse_chunks.py) fuses the depth maps in 16 spatial chunks and merges them. The result is a **33.5M-point** dense cloud. [`recon/add_spire.py`](recon/add_spire.py) and [`recon/spire_dense.py`](recon/spire_dense.py) add extra registration and densification for the spire.

### Gaussian splat (gsplat)

[`splat/`](splat/): [`prepare_data.py`](splat/prepare_data.py) → [`train.sh`](splat/train.sh) (gsplat `default` strategy, 30k steps, data factor 2, resumes from checkpoints after CUDA OOM) → [`render_orbit.py`](splat/render_orbit.py).

- **1.19M Gaussians**
- **PSNR 21.7 / SSIM 0.71** on 19 held-out photos

The tower, clocks, belfry and arcade come out sharp. The ground, trees and spire tip are softer.

![Splat renders next to real photos](docs/images/splat_vs_photos.jpg)
*Pairs: real photo (left) and splat render from the same camera (right).*

![Splat orbit frames](docs/images/splat_orbit_frames.jpg)

### MVS mesh

Poisson mesh from the dense cloud, cropped to the tower and plaza and lightly Taubin-smoothed: **4.1M vertices / 8.2M triangles** with vertex colours. The brick shaft, belfry and arcade are well defined. The spire cone is lumpy because its slate surface has little texture to match.

![MVS mesh, coloured and shaded](docs/images/mvs_mesh.png)

### Cleaned mesh (v4 → v5)

[`final/clean_mesh_work/`](final/clean_mesh_work/) contains the scripts and review notes for each iteration.

- **v4** (0.88M vertices). The shaft, clock stage, belfry and arcade come from the scan: the MVS mesh was chosen region by region over two splat-depth fusions, then walls were plane-snapped and edges sharpened. The cupola and spire were too sparse in the scan, so they are **modelled** from reference photos.

  ![Clean mesh v4](docs/images/clean_mesh_v4.png)

- **v5** (2.03M vertices). One consistent style from top to bottom: crisp limestone trim and running-bond brick. Clock dials, windows, arcade arches, a Guastavino-style tile vault, and the steps were rebuilt as clean geometry.

  <p align="center">
    <img src="docs/images/clean_mesh_v5_arcade.png" alt="v5 arcade" height="300">
    <img src="docs/images/clean_mesh_v5_belfry.png" alt="v5 belfry" height="300">
  </p>

  Known issues: sawtooth edges where the vault meets stone, about 2.5 % sliver triangles, and 62 small holes, so the mesh isn't fully watertight.

> **Scanned vs modelled:** v4 and v5 are cleaned-up and partly modelled meshes, not raw scan output. The MVS mesh and the splat are the true reconstructions.

---

## Repository layout

```
preprocess_belltower.py   video -> 294 selected frames
run_colmap.py             three COLMAP configs (c1/c2/c3) + stats
prep_nerf_inputs.py       COLMAP -> Nerfstudio transforms
colmap/                   per-config logs, .ini, stats.json, results tables
colab/                    Nerfstudio experiment code (Colab)
recon/                    combined 878-frame + photo reconstruction, dense + mesh
splat/                    gsplat data prep, training, rendering
web/scripts/              outside-photo collection and cleaning
final/clean_mesh_work/    mesh cleanup scripts and reviews (v2-v5)
report/pdf/               write-ups and the NeRF notebook
docs/images/              figures used in this README
```

**Models:** the `.ply` files (splat 281 MB, MVS mesh 169 MB, dense cloud 903 MB, clean meshes 36–64 MB) and the orbit video are too big for git, so they're attached to the [v1.0 release](https://github.com/lemus-D/belltower/releases/tag/v1.0) instead.

**Not included** (about 136 GB): the source videos, extracted frames, COLMAP databases, depth maps and checkpoints. Outside photos aren't included either: several came from web image search and their licences are unknown.

## Tools

COLMAP 4.2.1 (Windows, CUDA) · Nerfstudio 1.1.5 (Colab T4) · gsplat (WSL2, RTX 4070 8 GB) · Open3D / NumPy / SciPy / trimesh / PyMeshLab · OpenCV · ffmpeg
