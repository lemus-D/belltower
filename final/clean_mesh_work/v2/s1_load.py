"""Stage 1: load M, go to tower frame, cut the plaza ground to a flat floor, remove degenerate/non-manifold faces and floaters."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
import open3d as o3d
HB=-0.15; CHEB=1.12
R,ce2=frame()
X,C,F=read_mesh(W+'../../recon/dense/meshed-clean.ply'); print('loaded',len(X),len(F),flush=True)
Y=((X.astype(np.float64)-ce2)@R.T).astype(np.float32); del X
# orientation check: shaft faces should point outward
Nv=vertex_normals(Y,F)
sh=(Y[:,2]>1.5)&(Y[:,2]<3.0)
print('outward frac shaft',np.mean((Nv[sh,:2]*Y[sh,:2]).sum(1)>0))
cheb=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
# flatten the ground
Y[Y[:,2]<HB,2]=HB
flat=(Y[F,2]<=HB+1e-6).all(1)
far=(cheb[F]>CHEB).any(1)
keep=~(flat|far)
Y,C,F,idx=compact(Y,C,F,keep); print('after ground cut',len(Y),len(F))
# open3d cleanup
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y.astype(np.float64)),o3d.utility.Vector3iVector(F))
m.remove_duplicated_triangles(); m.remove_duplicated_vertices(); m.remove_degenerate_triangles(); m.remove_non_manifold_edges()
m.remove_unreferenced_vertices()
print('o3d clean',len(m.vertices),len(m.triangles))
F=np.asarray(m.triangles).astype(np.int32); Y2=np.asarray(m.vertices).astype(np.float32)
# vertices may have been merged (dup vertices): recolour by nearest original vertex
from scipy.spatial import cKDTree
t=cKDTree(Y); d,i=t.query(Y2); C=C[i]; Y=Y2
n,lab=components(F,len(Y)); cnt=np.bincount(lab[F[:,0]],minlength=n)
big=np.nonzero(cnt>0.001*len(F))[0]; print('components',n,'big',big,cnt[big])
keepf=np.isin(lab[F[:,0]],big)
Y,C,F,_=compact(Y,C,F,keepf); print('after components',len(Y),len(F))
loops=boundary_loops(F,len(Y)); L=np.array([len(l) for l in loops]); print('boundary loops',len(loops),'len pct',np.percentile(L,[50,90,99,100]) if len(L) else None)
np.savez('cache/s1.npz',Y=Y,C=C,F=F)
