"""Stage 5: quadric decimation to ~1.5M triangles, colour resample from the full-resolution cleaned mesh, final cleanup, export in the COLMAP frame."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
import open3d as o3d
from scipy.spatial import cKDTree
TARGET=int(sys.argv[1]) if len(sys.argv)>1 else 1500000
DEC=int(0.45*TARGET)
d=np.load('cache/s4.npz'); Y,C,F=d['Y'],d['C'],d['F']
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y.astype(np.float64)),o3d.utility.Vector3iVector(F))
m=m.simplify_quadric_decimation(target_number_of_triangles=DEC,boundary_weight=4.0)
m.remove_degenerate_triangles(); m.remove_duplicated_triangles(); m.remove_non_manifold_edges(); m.remove_unreferenced_vertices()
Yd=np.asarray(m.vertices).astype(np.float32); Fd=np.asarray(m.triangles).astype(np.int32); print('decimated',len(Yd),len(Fd),flush=True)
# top up to the triangle budget by splitting the longest edges (adds colour sampling density on flat walls; geometry unchanged)
for ps in range(6):
    need=(TARGET-len(Fd))//2
    if need<2000: break
    nv_=len(Yd); a=np.concatenate([Fd[:,0],Fd[:,1],Fd[:,2]]).astype(np.int64); b=np.concatenate([Fd[:,1],Fd[:,2],Fd[:,0]]).astype(np.int64)
    uk=np.unique(np.minimum(a,b)*nv_+np.maximum(a,b)); Ls=np.linalg.norm(Yd[uk//nv_]-Yd[uk%nv_],axis=1)
    thr=max(np.partition(Ls,-min(need,len(Ls)-1))[-min(need,len(Ls)-1)],0.0055) if need<len(Ls) else 0.0055
    Yd,Fd=split_edges(Yd,Fd,lambda L:L>=thr); print('split pass',ps,'thr %.4f'%thr,'tris',len(Fd),flush=True)
# colour resample (inverse distance, k=4)
tr=cKDTree(Y); dist,ii=tr.query(Yd,k=4); w=1/(dist+2e-4); w/=w.sum(1,keepdims=True)
Cd=np.clip((C[ii].astype(np.float32)*w[:,:,None]).sum(1),0,255).astype(np.uint8)
# keep the cone's own colours exactly (nearest)
n,lab=components(Fd,len(Yd)); cnt=np.bincount(lab[Fd[:,0]],minlength=n); big=np.nonzero(cnt>0.0005*len(Fd))[0]
Yd,Cd,Fd,_=compact(Yd,Cd,Fd,np.isin(lab[Fd[:,0]],big))
# orientation: outward on the shaft
Nv=vertex_normals(Yd,Fd); sh=(Yd[:,2]>1.5)&(Yd[:,2]<3.0); print('outward frac shaft',np.mean((Nv[sh,:2]*Yd[sh,:2]).sum(1)>0))
np.savez('cache/s5.npz',Y=Yd,C=Cd,F=Fd)
ui,uj,cnt=undirected(Fd,len(Yd)); print('final verts',len(Yd),'tris',len(Fd),'non-manifold edges',(cnt>2).sum(),'boundary edges',(cnt==1).sum())
loops=boundary_loops(Fd,len(Yd)); print('boundary loops (real openings)',len(loops),sorted([len(l) for l in loops])[::-1][:6])
R,ce2=frame(); X=(Yd.astype(np.float64)@R+ce2).astype(np.float32)
write_ply(W+'bell_tower_mesh_clean_v2.ply',X,Cd,Fd); print('written')
