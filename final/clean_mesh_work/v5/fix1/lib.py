"""fix1/lib.py - helpers (tower-local frame, z up). Rendering with the exact rasteriser in rast.py plus a depth-based ambient-occlusion shade."""
import sys, importlib.util as iu
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2')
import numpy as np
from PIL import Image
import load
_sp = iu.spec_from_file_location('rast', 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1/rast.py'); rast = iu.module_from_spec(_sp); _sp.loader.exec_module(rast)
FX = 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1/'
def load_ply_local(path):
    X, C, F = load.read_ply(path); return load.to_local(X).astype(np.float64), C, F.astype(np.int64)
def ao(dep, scale, rad=(3, 6, 12), strength=0.55, dmax=0.03):
    """screen-space occlusion from depth (nearer = larger). scale=1 px unit in world. returns factor in [1-strength,1]"""
    d = np.where(np.isnan(dep), -1e9, dep); H, W = d.shape; occ = np.zeros((H, W)); n = 0
    for r in rad:
        for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r), (r, r), (-r, -r), (r, -r), (-r, r)):
            sh = np.roll(np.roll(d, dy, 0), dx, 1)
            occ += np.clip((sh - d) / dmax, 0, 1); n += 1
    occ /= n; occ[np.isnan(dep)] = 0
    return 1 - strength * occ
def view(Y, C, F, az, el, ce, hw, hh, W, ss=1, aoon=True, dmax=None):
    col, gry, dep = rast.render(Y, C, F, az, el, ce, hw, hh, W, ss=ss)
    if aoon:
        # depth at output resolution
        if ss > 1:
            d2 = dep[:dep.shape[0] // ss * ss, :dep.shape[1] // ss * ss].reshape(dep.shape[0] // ss, ss, -1, ss)
            dep = np.nanmax(d2, axis=(1, 3)) if False else np.nanmean(d2, axis=(1, 3))
        a = ao(dep, 2 * hw / W, dmax=dmax if dmax else 0.6 * hw / 10)
        col = (col * a[..., None]).astype(np.uint8); gry = (gry * a[..., None]).astype(np.uint8)
    return col, gry, dep
def sheet(path, ims): Image.fromarray(np.concatenate(ims, 1)).save(path)
