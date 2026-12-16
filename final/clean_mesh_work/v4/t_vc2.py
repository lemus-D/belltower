import sys; sys.path.insert(0,'.')
import numpy as np, open3d as o3d
from meshlib import *
d=np.load('cache/s4.npz'); Y,C,F=d['Y'],d['C'],d['F']
ui,uj,c=undirected(F,len(Y)); print('s4: nm',(c>2).sum(),'bd',(c==1).sum())
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y.astype(np.float64)),o3d.utility.Vector3iVector(F))
m=m.simplify_vertex_clustering(0.0062,contraction=o3d.geometry.SimplificationContraction.Average)
Fd=np.asarray(m.triangles); Yd=np.asarray(m.vertices)
ui,uj,c=undirected(Fd,len(Yd)); print('raw cluster: tris',len(Fd),'nm',(c>2).sum(),'bd',(c==1).sum())
m.remove_degenerate_triangles(); m.remove_duplicated_triangles(); m.remove_unreferenced_vertices()
Fd=np.asarray(m.triangles); Yd=np.asarray(m.vertices)
ui,uj,c=undirected(Fd,len(Yd)); print('clean: tris',len(Fd),'nm',(c>2).sum(),'bd',(c==1).sum())
m.remove_non_manifold_edges(); m.remove_unreferenced_vertices()
Fd=np.asarray(m.triangles); Yd=np.asarray(m.vertices)
ui,uj,c=undirected(Fd,len(Yd)); print('rm nm: tris',len(Fd),'nm',(c>2).sum(),'bd',(c==1).sum())
# orientation conflicts: directed edge used twice
E=edges_of(Fd); k=E[:,0].astype(np.int64)*len(Yd)+E[:,1]; u,cc=np.unique(k,return_counts=True); print('same-direction duplicate edges',(cc>1).sum())
