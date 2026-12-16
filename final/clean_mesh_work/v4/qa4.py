import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
import open3d as o3d
d=np.load('cache/s6e.npz'); Y,C,F=d['Y'],d['C'],d['F']
ui,uj,cnt=undirected(F,len(Y)); print('verts',len(Y),'tris',len(F),'nonmanifold',(cnt>2).sum(),'boundary',(cnt==1).sum())
n,_=components(F,len(Y)); print('components',n)
Q=Y[F]; ar=np.linalg.norm(np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=1)/2; print('degenerate (<1e-9)',(ar<1e-9).sum(),'min area',ar.min())
lp=boundary_loops(F,len(Y)); lp.sort(key=len,reverse=True)
print('loops',len(lp))
for l in lp[:14]:
    P=Y[l]; print(len(l),'ctr',P.mean(0).round(2),'zrange',P[:,2].min().round(2),P[:,2].max().round(2))
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y.astype(np.float64)),o3d.utility.Vector3iVector(F))
print('watertight',m.is_watertight(),'edge manifold',m.is_edge_manifold(),'vertex manifold',m.is_vertex_manifold())
si=np.asarray(m.get_self_intersecting_triangles()) if True else []
print('self-intersecting pairs',len(si))
if len(si):
    cz=Y[F[si.ravel()]].mean(1)[:,2]
    hh,e=np.histogram(cz,bins=[-0.2,0,0.5,0.95,1.5,3.8,4.6,6]); print(list(zip(e[:-1],hh)))
print('z range',Y[:,2].min(),Y[:,2].max())
