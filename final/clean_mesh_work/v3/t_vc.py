import sys; sys.path.insert(0,'.')
import numpy as np, open3d as o3d
from meshlib import *
d=np.load('cache/s4.npz'); Y,C,F=d['Y'],d['C'],d['F']
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y.astype(np.float64)),o3d.utility.Vector3iVector(F))
for v in (0.0042,0.0050,0.0058):
    mm=m.simplify_vertex_clustering(v,contraction=o3d.geometry.SimplificationContraction.Average)
    mm.remove_degenerate_triangles(); mm.remove_duplicated_triangles(); mm.remove_unreferenced_vertices()
    F2=np.asarray(mm.triangles); print(v,len(mm.vertices),len(F2),'nonmanifold edge',(~mm.is_edge_manifold(allow_boundary_edges=True)),'boundary loops',flush=True)
