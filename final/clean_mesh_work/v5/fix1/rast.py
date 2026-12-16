"""fix1/rast.py - exact orthographic triangle rasteriser (z-buffer) for close-ups. Same camera convention as v5/render_close.py.
render(Y,C,F,az,elev,centre,hw,hh,W, ss=1) -> colour, shaded, depth (larger depth = nearer). Pixel-centre sampling, no stochastic sampling (so no speckle)."""
import numpy as np
from PIL import Image
def cam(az, elev):
    t = np.radians(az); e = np.radians(elev)
    ax = np.array([np.cos(t), np.sin(t), 0], np.float64); view = np.array([-np.sin(t), np.cos(t), 0], np.float64)
    cdir = np.cos(e) * view + np.sin(e) * np.array([0, 0, 1.0]); upv = np.cross(cdir, ax); upv *= 1 if upv[2] > 0 else -1
    return ax, cdir, upv
def render(Y, C, F, az, elev, centre, hw, hh, W, ss=1, light_dir=None):
    W *= ss; pix = 2 * hw / W; H = int(2 * hh / pix)
    ax, cdir, upv = cam(az, elev); centre = np.asarray(centre, np.float64)
    P = Y.astype(np.float64) - centre
    sx = (hw - P @ ax) / pix; sy = (hh - P @ upv) / pix; sd = P @ cdir   # screen right = -ax: true (non-mirrored) view from outside
    S = np.stack([sx, sy, sd], 1)
    tri = S[F]  # (n,3,3)
    x0 = np.floor(tri[:, :, 0].min(1)).astype(np.int64); x1 = np.ceil(tri[:, :, 0].max(1)).astype(np.int64)
    y0 = np.floor(tri[:, :, 1].min(1)).astype(np.int64); y1 = np.ceil(tri[:, :, 1].max(1)).astype(np.int64)
    keep = (x1 >= 0) & (x0 < W) & (y1 >= 0) & (y0 < H)
    n3 = np.cross(Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]]); nl = np.linalg.norm(n3, axis=1); n3 = n3 / (nl[:, None] + 1e-30)
    idx = np.nonzero(keep & (nl > 0))[0]
    light = 0.6 * cdir + 0.5 * upv + 0.4 * ax if light_dir is None else np.asarray(light_dir, float); light = light / np.linalg.norm(light)
    col = np.full((H, W, 3), 255, np.uint8); gry = col.copy(); dep = np.full((H, W), -np.inf, np.float64)
    wx = np.minimum(x1[idx], W) - np.maximum(x0[idx], 0) + 1; wy = np.minimum(y1[idx], H) - np.maximum(y0[idx], 0) + 1
    size = np.maximum(wx, wy)
    hits_p = []; hits_d = []; hits_t = []; hits_b = []
    def flush():
        if not hits_p: return
        p = np.concatenate(hits_p); d = np.concatenate(hits_d); t = np.concatenate(hits_t); b = np.concatenate(hits_b)
        o = np.argsort(d, kind='stable'); p, d, t, b = p[o], d[o], t[o], b[o]
        # keep last (nearest) per pixel among this batch, then merge with zbuffer
        py, px = p // W, p % W
        m = d > dep[py, px]
        # within the batch the last assignment wins (nearest) because sorted ascending
        py, px, d, t, b = py[m], px[m], d[m], t[m], b[m]
        dep[py, px] = d
        c0 = C[F[t, 0]].astype(np.float64); c1 = C[F[t, 1]].astype(np.float64); c2 = C[F[t, 2]].astype(np.float64)
        cc = c0 * b[:, 0:1] + c1 * b[:, 1:2] + c2 * b[:, 2:3]
        col[py, px] = np.clip(cc, 0, 255).astype(np.uint8)
        sh = np.clip(np.abs(n3[t] @ light), 0, 1) * 0.85 + 0.15
        gry[py, px] = (sh[:, None] * np.array([235, 232, 225])).astype(np.uint8)
        hits_p.clear(); hits_d.clear(); hits_t.clear(); hits_b.clear()
    # process by size classes
    edges = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1 << 30]
    nacc = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = idx[(size >= lo) & (size < hi)] if lo > 1 else idx[size < hi]
        if len(sel) == 0: continue
        K = int(min(hi - 1, max(size[(size >= lo) & (size < hi)].max() if lo > 1 else size[size < hi].max(), 1)))
        A = tri[sel]; X0 = np.maximum(x0[sel], 0); Y0 = np.maximum(y0[sel], 0)
        ax_, ay_, az_ = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
        e1x, e1y, e1z = A[:, 1, 0] - ax_, A[:, 1, 1] - ay_, A[:, 1, 2] - az_
        e2x, e2y, e2z = A[:, 2, 0] - ax_, A[:, 2, 1] - ay_, A[:, 2, 2] - az_
        det = e1x * e2y - e2x * e1y; ok = np.abs(det) > 1e-12
        sel, X0, Y0, ax_, ay_, az_, e1x, e1y, e1z, e2x, e2y, e2z, det = [a[ok] for a in (sel, X0, Y0, ax_, ay_, az_, e1x, e1y, e1z, e2x, e2y, e2z, det)]
        if len(sel) == 0: continue
        wxs = np.minimum(x1[sel], W) - X0 + 1; wys = np.minimum(y1[sel], H) - Y0 + 1
        for dy in range(K):
            for dx in range(K):
                m = (dx < wxs) & (dy < wys)
                if not m.any(): continue
                px = X0[m] + dx; py = Y0[m] + dy
                qx = px + 0.5 - ax_[m]; qy = py + 0.5 - ay_[m]
                u = (qx * e2y[m] - e2x[m] * qy) / det[m]; v = (e1x[m] * qy - qx * e1y[m]) / det[m]
                eps = -1e-9
                inn = (u >= eps) & (v >= eps) & (u + v <= 1 + 1e-9) & (px < W) & (py < H)
                if not inn.any(): continue
                u = u[inn]; v = v[inn]; w = 1 - u - v; mm = np.nonzero(m)[0][inn]
                d = az_[mm] + u * e1z[mm] + v * e2z[mm]
                hits_p.append(py[inn] * W + px[inn]); hits_d.append(d); hits_t.append(sel[mm]); hits_b.append(np.stack([w, u, v], 1))
                nacc += len(d)
                if nacc > 6_000_000: flush(); nacc = 0
    flush()
    dep[~np.isfinite(dep)] = np.nan
    if ss > 1:
        def down(a):
            h, w = a.shape[0] // ss * ss, a.shape[1] // ss * ss
            return a[:h, :w].reshape(h // ss, ss, w // ss, ss, 3).astype(np.float32).mean((1, 3)).astype(np.uint8)
        col, gry = down(col), down(gry)
    return col, gry, dep
def saveimg(path, *ims): Image.fromarray(np.concatenate(ims, 1)).save(path)
