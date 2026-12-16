"""Clean CSG model of the arcade (loggia), cornice, balustrade, roof deck and shaft stub, unioned with the steps part.
Tower-local frame, z up.  Output: model_raw.npz  (V local float32, F, fid)  fid: <1000 material ids, >=1000 -> 1000+steps-part face."""
import sys, time
sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/w'); sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
from mlib import *
t0 = time.time()
ZB = -0.17; ZF = -0.0575; ZL = -0.075
WO = 0.729          # brick wall plane
PO = 0.739          # pilaster / corner face
WALL_TOP = 0.59
CORE = 0.348; OUTIN = 0.575          # corridor from core wall to inner face of the outer wall
ZSP = 0.40; RV = (OUTIN - CORE) / 2; YC = (OUTIN + CORE) / 2
ZSTUB1 = 1.14
STUB_RECT = dict(px=0.34741, nx=0.34888, py=0.34987, ny=0.34631)
FACE_ANG = [0, -90, 180, 90]                      # +y, +x, -y, -x
FACE_HW = [STUB_RECT['py'], STUB_RECT['px'], STUB_RECT['ny'], STUB_RECT['nx']]
# material ids
ID_WALL, ID_LIME, ID_DOOR, ID_BRONZE, ID_GLASS, ID_ROOF, ID_SHAFT = 0, 1, 2, 3, 4, 5, 6
ID_CAVL, ID_CAVU, ID_ARCL, ID_ARCU, ID_DOORREC, ID_WINREC = 10, 11, 12, 13, 14, 15


def all4(m):
    return [rotz(m, a) for a in (0, 90, 180, 270)]


def build():
    # ---------------- cutters ----------------
    cut = []
    cav_low = prism([(CORE, ZF), (OUTIN, ZF), (OUTIN, ZSP), (CORE, ZSP)], 'x', -OUTIN, OUTIN, ID_CAVL)
    ang = np.linspace(0, np.pi, 49)
    cav_up = prism([(YC + RV * np.cos(a), ZSP + RV * np.sin(a)) for a in ang], 'x', -OUTIN, OUTIN, ID_CAVU)
    cut += all4(cav_low) + all4(cav_up)
    arches = [(0.0, 0.13, 0.37), (0.484, 0.112, 0.367), (-0.484, 0.112, 0.367)]
    for c, hw, zs in arches:
        lo = prism([(c - hw, ZF), (c + hw, ZF), (c + hw, zs), (c - hw, zs)], 'y', 0.55, 0.80, ID_ARCL)
        up = prism([(c + hw * np.cos(a), zs + hw * np.sin(a)) for a in np.linspace(0, np.pi, 41)], 'y', 0.55, 0.80, ID_ARCU)
        cut += all4(lo) + all4(up)
    door_rec = box(-0.064, 0.064, 0.336, 0.36, ZF, 0.262, ID_DOORREC)
    cut += all4(door_rec)
    block = box(-WO, WO, -WO, WO, ZB, WALL_TOP, ID_WALL)
    block = block - union(cut)
    print('block', time.time() - t0)

    # ---------------- additions ----------------
    add = []

    def ped(t0_, t1_, y0=0.70, y1=PO):
        w = t1_ - t0_; tc = (t0_ + t1_) / 2
        parts = [box(t0_, t1_, y0, y1, ZL, 0.535, ID_LIME),
                 box(t0_ - 0.004, t1_ + 0.004, y0, y1 + 0.003, ZL, -0.045, ID_LIME),
                 box(t0_ - 0.004, t1_ + 0.004, y0, y1 + 0.002, 0.535, 0.575, ID_LIME),
                 box(t0_ - 0.008, t1_ + 0.008, y0, y1 + 0.004, 0.575, 0.59, ID_LIME)]
        for s in (-1, 1):
            parts.append(cyl_y(tc + s * (w / 2 + 0.002), 0.553, 0.0105, y0, y1 + 0.003, ID_LIME, 20))
        return union(parts)
    for tc in (0.269, -0.269):
        add += all4(ped(tc - 0.038, tc + 0.038))
    add += all4(ped(0.667, 0.739)); add += all4(ped(-0.739, -0.667))
    for c, hw, zs in arches:
        outer = CrossSection([np.array(arch_poly(c, hw + 0.03, ZL, zs))])
        inner = CrossSection([np.array(arch_poly(c, hw, ZL - 0.05, zs))])
        band = outer - inner
        bm = Manifold.extrude(band, 0.036)
        T = np.array([[1, 0, 0, 0], [0, 0, -1, 0.735], [0, 1, 0, 0]], float)
        bm = tag(bm.transform(T), ID_LIME)
        crown = zs + hw
        ktop = 0.56 if hw > 0.12 else 0.55
        kb = crown + 0.012
        kw0, kw1 = (0.034, 0.046) if hw > 0.12 else (0.030, 0.040)
        key = prism([(c - kw0 / 2, kb), (c + kw0 / 2, kb), (c + kw1 / 2, ktop), (c - kw1 / 2, ktop)], 'y', 0.70, 0.746, ID_LIME)
        add += all4(bm) + all4(key)
    for t in (0.18, -0.18, 0.363, -0.363, 0.609, -0.609):
        add += all4(cyl_y(t, 0.535, 0.027, 0.715, WO + 0.006, ID_LIME, 40))
    # entablature
    add.append(box(-0.740, 0.740, -0.740, 0.740, WALL_TOP - 0.01, 0.608, ID_LIME))
    add.append(box(-0.743, 0.743, -0.743, 0.743, 0.608, 0.68, ID_LIME))
    add.append(box(-0.748, 0.748, -0.748, 0.748, 0.68, 0.69, ID_LIME))
    add.append(frustum(0.748, 0.776, 0.69, 0.715, ID_LIME))
    add.append(box(-0.789, 0.789, -0.789, 0.789, 0.715, 0.745, ID_LIME))
    add.append(frustum(0.789, 0.752, 0.745, 0.78, ID_LIME))
    dent = union([box(c - 0.00375, c + 0.00375, 0.74, 0.751, 0.662, 0.678, ID_LIME) for c in np.arange(-0.735, 0.7351, 0.015)])
    add += all4(dent)
    # deck + balustrade
    add.append(box(-0.7115, 0.7115, -0.7115, 0.7115, 0.58, 0.795, ID_ROOF))

    def ring(ho, hi, z0, z1, i=ID_LIME):
        return box(-ho, ho, -ho, ho, z0, z1, i) - box(-hi, hi, -hi, hi, z0 - 1, z1 + 1, i)
    add.append(ring(0.7345, 0.7115, 0.78, 0.81))
    add.append(ring(0.7345, 0.7115, 0.885, 0.915))
    add.append(ring(0.7365, 0.7095, 0.915, 0.925))
    bal_pts = [(0, 0.809), (0.0072, 0.809), (0.0072, 0.813), (0.0058, 0.815), (0.0085, 0.826), (0.0097, 0.836), (0.0085, 0.846), (0.0048, 0.856),
               (0.0042, 0.864), (0.0060, 0.872), (0.0068, 0.876), (0.0068, 0.887), (0, 0.887)]
    bal = tag(Manifold.revolve(CrossSection([np.array(bal_pts)]), 12), ID_LIME)

    def panel(ta, tb):
        n = int(round((tb - ta) / 0.0232)); p = (tb - ta) / n
        return [bal.translate([ta + (k + 0.5) * p, 0.7230, 0]) for k in range(n)]
    bals = union(panel(0.294, 0.689) + panel(-0.244, 0.244) + panel(-0.689, -0.294))
    add += all4(bals)

    def pier(t0_, t1_):
        p = box(t0_, t1_, 0.689, 0.739, 0.78, 0.935, ID_LIME)
        rec = box((t0_ + t1_) / 2 - 0.017, (t0_ + t1_) / 2 + 0.017, 0.737, 0.75, 0.80, 0.915, ID_LIME)
        p = p - rec
        cap = box(t0_ - 0.004, t1_ + 0.004, 0.685, 0.743, 0.935, 0.945, ID_LIME)
        top = tag(Manifold.extrude(CrossSection.square([t1_ - t0_ + 0.008, 0.058], center=True), 0.012, 0, 0.0, (0.4, 0.4)).translate([(t0_ + t1_) / 2, 0.714, 0.945]), ID_LIME)
        return union([p, cap, top])
    add += all4(pier(0.244, 0.294)) + all4(pier(-0.294, -0.244)) + all4(pier(0.689, 0.739))
    # door furniture on the core wall
    dz = [box(0.064, 0.0785, 0.346, 0.352, ZF, 0.2745, ID_LIME), box(-0.0785, -0.064, 0.346, 0.352, ZF, 0.2745, ID_LIME),
          box(-0.0785, 0.0785, 0.346, 0.352, 0.262, 0.2745, ID_LIME), box(-0.0865, 0.0865, 0.343, 0.356, 0.2745, 0.285, ID_LIME),
          cyl_y(0, 0.345, 0.03, 0.345, 0.354, ID_LIME, 40)]
    el = [(np.cos(a) * 0.012, 0.21 + np.sin(a) * 0.027) for a in np.linspace(0, 2 * np.pi, 33)[:-1]]
    for s in (1, -1):
        dz.append(prism([(s * 0.104 + p[0], p[1]) for p in el], 'y', 0.345, 0.352, ID_BRONZE))
    add += all4(union(dz))
    # shaft stub with 4th-row windows
    R = STUB_RECT
    stub = box(-R['nx'], R['px'], -R['ny'], R['py'], 0.79, ZSTUB1, ID_SHAFT)
    wcut = []; wadd = []
    for k in range(4):
        hwk = FACE_HW[k]
        if k == 0:        # +y face carries a small louvre panel instead of windows
            wcut.append(box(-0.059, 0.059, hwk - 0.014, hwk + 0.01, 0.990, 1.067, 16))
            for zz in np.arange(0.9965, 1.0651, 0.0114):
                wadd.append(box(-0.059, 0.059, hwk - 0.012, hwk - 0.004, zz, zz + 0.0055, ID_LIME))
            wadd.append(box(-0.067, 0.067, hwk - 0.004, hwk + 0.004, 1.067, 1.077, ID_LIME))
            wadd.append(box(-0.065, 0.065, hwk - 0.004, hwk + 0.004, 0.982, 0.990, ID_LIME))
            continue
        for tc in (-0.11, 0.11):
            wcut.append(rotz(box(tc - 0.025, tc + 0.025, hwk - 0.02, hwk + 0.01, 0.971, 1.071, ID_WINREC), FACE_ANG[k]))
            wadd.append(rotz(box(tc - 0.040, tc + 0.040, hwk - 0.004, hwk + 0.006, 1.071, 1.093, ID_LIME), FACE_ANG[k]))
            wadd.append(rotz(box(tc - 0.032, tc + 0.032, hwk - 0.004, hwk + 0.005, 0.961, 0.971, ID_LIME), FACE_ANG[k]))
            wadd.append(rotz(box(tc - 0.025, tc + 0.025, hwk - 0.0195, hwk - 0.0155, 1.018, 1.024, ID_LIME), FACE_ANG[k]))
    stub = stub - union(wcut)
    add += [stub] + wadd
    print('adds', len(add), time.time() - t0)
    arc = block + union(add)
    print('arcade', time.time() - t0); check(arc, 'arcade')
    return arc


if __name__ == '__main__':
    arc = build()
    # ---------------- steps part ----------------
    V = np.load('../steps/part_local_V.npy').astype(np.float64); F = np.load('../steps/part_F.npy')
    key = np.round(V * 1e5).astype(np.int64)
    uk, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Vw = V[idx]; Fw = inv.ravel()[F]
    fid = 1000 + np.arange(len(F), dtype=np.uint32)
    steps = Manifold(M.Mesh(np.array(Vw, dtype=np.float32), np.array(Fw, dtype=np.uint32), face_id=fid))
    check(steps, 'steps')
    res = arc + steps
    check(res, 'result')
    ms = res.to_mesh()
    np.savez('model_raw.npz', V=np.array(ms.vert_properties[:, :3], dtype=np.float32), F=np.array(ms.tri_verts, dtype=np.int32), fid=np.array(ms.face_id, dtype=np.uint32))
    print('done', time.time() - t0)
