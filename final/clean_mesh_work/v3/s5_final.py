"""v3 stage 5: quadric decimation + uniform edge splitting of the lower tower, colour resample + per-face brick colour match, then weld the
parametric top (top.py) onto the cut loop at the rail top, and export in the COLMAP frame."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
import open3d as o3d
from scipy.spatial import cKDTree
from top import build_top
ZB=4.545
DEC=int(sys.argv[1]) if len(sys.argv)>1 else 500000
LMAX=float(sys.argv[2]) if len(sys.argv)>2 else 0.0058
d=np.load('cache/s4.npz'); Y,C,F=d['Y'],d['C'],d['F']
print('input',len(Y),len(F),flush=True)
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y.astype(np.float64)),o3d.utility.Vector3iVector(F))
m=m.simplify_quadric_decimation(target_number_of_triangles=DEC,boundary_weight=8.0)
m.remove_degenerate_triangles(); m.remove_duplicated_triangles(); m.remove_non_manifold_edges(); m.remove_unreferenced_vertices()
Yd=np.asarray(m.vertices).astype(np.float32); Fd=np.asarray(m.triangles).astype(np.int32); print('decimated',len(Yd),len(Fd),flush=True)
lp=boundary_loops(Fd,len(Yd)); lt=[l for l in lp if Yd[l][:,2].mean()>ZB-0.05 and len(l)>100]
print('top loops after decimation',[len(l) for l in lt])
Yd[list(set(v for l in lt for v in l)),2]=ZB
# isotropic remesh (MeshLab explicit remesher): uniform ~LMAX edges everywhere -> the vertex-colour sampling density is uniform (~6 mm), so the flat brick
# walls no longer interpolate colour across huge triangles (the star/fan smears of v2).  Geometry stays within the decimation error.
import pymeshlab as pml
ms=pml.MeshSet(); ms.add_mesh(pml.Mesh(Yd.astype(np.float64),Fd.astype(np.int32)))
ms.meshing_isotropic_explicit_remeshing(iterations=4,adaptive=False,targetlen=pml.PureValue(LMAX),featuredeg=35.0,checksurfdist=True,maxsurfdist=pml.PureValue(0.0015),reprojectflag=True)
mm=ms.current_mesh(); Yd=mm.vertex_matrix().astype(np.float32); Fd=mm.face_matrix().astype(np.int32); print('remeshed',len(Yd),len(Fd),flush=True)
ui,uj,cn=undirected(Fd,len(Yd)); print('remesh: non-manifold',(cn>2).sum(),'boundary',(cn==1).sum(),flush=True)
lp=boundary_loops(Fd,len(Yd)); lt=[l for l in lp if Yd[l][:,2].mean()>ZB-0.05 and len(l)>100]
print('top loops after remesh',[len(l) for l in lt]); Yd[list(set(v for l in lt for v in l)),2]=ZB
# clock faces: refine to ~3 mm so the Roman numerals keep their contrast (colour resampled at the full-res vertex spacing)
CLK=np.array([(0.350,0.015,3.346),(-0.350,-0.003,3.365),(-0.024,0.357,3.371),(0.008,-0.348,3.367)],np.float32)   # from the s4 plane fit / white-pixel centres
def near_clock(P,r): return (np.linalg.norm(P[:,None,:]-CLK[None],axis=2)<r).any(1)
for ps in range(1):
    def selc(L,ua,ub,Yv): return (L>0.0029)&near_clock((Yv[ua]+Yv[ub])/2,0.205)
    Yd,Fd=split_edges(Yd,Fd,selc,needs_ids=True); print('clock refine pass',ps,'tris',len(Fd),flush=True)
# colour resample from the full-resolution cleaned mesh (nearest sample on the clock faces to keep the numerals crisp, IDW k=4 elsewhere)
tr=cKDTree(Y); dist,ii=tr.query(Yd,k=4); w=1/(dist+2e-4); w/=w.sum(1,keepdims=True)
Cd=np.clip((C[ii].astype(np.float32)*w[:,:,None]).sum(1),0,255).astype(np.uint8)
ck=near_clock(Yd,0.185); Cd[ck]=C[ii[ck,0]]
# ---- per-face brick colour match (faces were lit differently: one pink, one purple-grey) -> low-frequency gain, 85 % of the way to the common mean
h_=Yd[:,2]; Cf_=Cd.astype(np.float32)
brick=(Cf_[:,0]-Cf_[:,2]>18)&(Cf_[:,0]>Cf_[:,1])&(Cf_.sum(1)<520)
faces=[(0,1),(0,-1),(1,1),(1,-1)]; med=[]
for ax,sg in faces:
    t=1-ax; sel=brick&(Yd[:,ax]*sg>0.30)&(np.abs(Yd[:,t])<0.28)&(h_>1.3)&(h_<2.9)
    med.append(np.median(Cf_[sel],axis=0)); print('face',ax,sg,'brick verts',int(sel.sum()),'median colour',med[-1].round(1))
med=np.array(med); tgt=med.mean(0); gains=(tgt[None]/med)**0.85; print('target',tgt.round(1),'gains',gains.round(3).tolist())
wf=np.stack([np.exp(10*np.clip(Yd[:,ax]*sg,0,None)/0.345) for ax,sg in faces],1); wf/=wf.sum(1,keepdims=True)
gv=wf@gains
fade=smoothstep(0.95,1.15,h_)*(1-smoothstep(3.70,3.85,h_))
bm=np.clip((Cf_[:,0]-Cf_[:,2]-8)/14,0,1)*np.clip((560-Cf_.sum(1))/60,0,1)
Cd=np.clip(Cf_*(1+(gv-1)*(fade*bm)[:,None]),0,255).astype(np.uint8)
n,lab=components(Fd,len(Yd)); cnt=np.bincount(lab[Fd[:,0]],minlength=n); big=np.nonzero(cnt>0.0005*len(Fd))[0]
Yd,Cd,Fd,_=compact(Yd,Cd,Fd,np.isin(lab[Fd[:,0]],big))
Nv=vertex_normals(Yd,Fd); sh=(Yd[:,2]>1.5)&(Yd[:,2]<3.0); print('outward frac shaft',np.mean((Nv[sh,:2]*Yd[sh,:2]).sum(1)>0))
# ---- weld the parametric top
lp=boundary_loops(Fd,len(Yd)); lt=[l for l in lp if np.abs(Yd[l][:,2]-ZB).max()<2e-3 and len(l)>200]
print('loops at the cut plane',[len(l) for l in lt])
loop=max(split_pinches(max(lt,key=len)),key=len); print('cut loop verts',len(loop),flush=True)
Yd[loop,2]=ZB
Zlev=ZB; STONE=(176,168,154)
Vt,Ct,Tt=build_top(Yd[loop],Cd[loop],Zlev,STONE)
L=len(loop)
mp=np.concatenate([np.array(loop),np.arange(len(Vt)-L)+len(Yd)])
Yall=np.concatenate([Yd,Vt[L:]]); Call=np.concatenate([Cd,Ct[L:]]); Fall=np.concatenate([Fd,mp[Tt].astype(np.int32)])
# drop degenerate faces and the odd non-manifold edge
Qa=Yall[Fall]; ara=np.linalg.norm(np.cross(Qa[:,1]-Qa[:,0],Qa[:,2]-Qa[:,0]),axis=1)/2
keepf=ara>1e-10; print('degenerate faces dropped',int((~keepf).sum())); Fall=Fall[keepf]
for _ in range(3):
    ui,uj,cnt=undirected(Fall,len(Yall)); bad=np.nonzero(cnt>2)[0]
    if len(bad)==0: break
    kb=set((ui[bad].astype(np.int64)*len(Yall)+uj[bad]).tolist()); a_=np.minimum(Fall[:,[0,1,2]],Fall[:,[1,2,0]]).astype(np.int64); b_=np.maximum(Fall[:,[0,1,2]],Fall[:,[1,2,0]]).astype(np.int64)
    keys=a_*len(Yall)+b_; hit=np.isin(keys,np.array(list(kb))).any(1)
    # remove only the smallest-area face on each bad edge
    idx=np.nonzero(hit)[0]; rm=idx[np.argsort(ara[keepf][idx])[:len(bad)]]; keep2=np.ones(len(Fall),bool); keep2[rm]=False; Fall=Fall[keep2]; ara=ara[keepf][keep2] if False else np.linalg.norm(np.cross(Yall[Fall][:,1]-Yall[Fall][:,0],Yall[Fall][:,2]-Yall[Fall][:,0]),axis=1)/2; keepf=np.ones(len(Fall),bool)
ui,uj,cnt=undirected(Fall,len(Yall)); print('final verts',len(Yall),'tris',len(Fall),'non-manifold edges',(cnt>2).sum(),'boundary edges',(cnt==1).sum())
loops=boundary_loops(Fall,len(Yall)); print('boundary loops (real openings)',len(loops),sorted([len(l) for l in loops])[::-1][:8])
np.savez('cache/s5.npz',Y=Yall,C=Call,F=Fall)
R,ce2=frame(); X=(Yall.astype(np.float64)@R+ce2).astype(np.float32)
write_ply(W+'bell_tower_mesh_clean_v3.ply',X,Call,Fall); print('written')
