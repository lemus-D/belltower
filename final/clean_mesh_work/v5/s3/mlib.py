"""manifold3d helpers (tower-local frame, z up)."""
import numpy as np, manifold3d as M
from manifold3d import Manifold, CrossSection

def tag(m, i):
    ms = m.to_mesh()
    vp = np.array(ms.vert_properties[:, :3], dtype=np.float32); tv = np.array(ms.tri_verts, dtype=np.uint32)
    return Manifold(M.Mesh(vp, tv, face_id=np.full(len(tv), i, dtype=np.uint32)))

def box(x0, x1, y0, y1, z0, z1, i=0):
    return tag(Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0]), i)

def prism(poly, axis, a0, a1, i=0):
    """extrude 2D polygon (CCW) along axis. axis 'y': poly in (x,z), y in [a0,a1]. axis 'x': poly in (y,z), x in [a0,a1]."""
    cs = CrossSection([np.asarray(poly, float)])
    m = Manifold.extrude(cs, a1 - a0)          # (u,v,w) w in [0,h]
    if axis == 'y':
        T = np.array([[1, 0, 0, 0], [0, 0, -1, a1], [0, 1, 0, 0]], float)   # x=u, y=a1-w, z=v
    else:
        T = np.array([[0, 0, 1, a0], [1, 0, 0, 0], [0, 1, 0, 0]], float)    # x=a0+w, y=u, z=v
    return tag(m.transform(T), i)

def cyl_y(cx, cz, r, y0, y1, i=0, n=32):
    m = Manifold.cylinder(y1 - y0, r, r, n)      # along z
    T = np.array([[1, 0, 0, cx], [0, 0, -1, y1], [0, 1, 0, cz]], float)
    return tag(m.transform(T), i)

def arch_poly(c, hw, zb, zs, n=40):
    pts = [(c - hw, zb), (c + hw, zb), (c + hw, zs)]
    for a in np.linspace(0, np.pi, n)[1:-1]:
        pts.append((c + hw * np.cos(a), zs + hw * np.sin(a)))
    pts.append((c - hw, zs))
    return pts

def frustum(h0, h1, z0, z1, i=0):
    """square frustum centred on axis, half-width h0 at z0 -> h1 at z1 (mitred)."""
    cs = CrossSection.square([2 * h0, 2 * h0], center=True)
    m = Manifold.extrude(cs, z1 - z0, 0, 0.0, (h1 / h0, h1 / h0)).translate([0, 0, z0])
    return tag(m, i)

def rotz(m, deg):
    return m.rotate([0, 0, deg]) if deg else m

def union(lst):
    lst = [m for m in lst if m is not None]
    return Manifold.batch_boolean(lst, M.OpType.Add)

def check(m, name=''):
    ms = m.to_mesh(); print(name, 'tris', len(ms.tri_verts), 'verts', len(ms.vert_properties), 'genus', m.genus(), 'vol', round(m.volume(), 5), 'status', m.status())
