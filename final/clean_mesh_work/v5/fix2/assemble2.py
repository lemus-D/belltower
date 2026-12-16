import sys, time, json
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2')
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from asm_lib import *
from holes import snap_boundary, fill_holes
from tj2 import tjunction_repair2
import comb, basecourse
from common2 import frame
from R import load
t0=time.time()
OUT=sys.argv[1] if len(sys.argv)>1 else 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/bell_tower_mesh_clean_v5_fix2.ply'
Y,C,F=load('../fix1/final_local.npz'); print('fix1',len(Y),len(F))
P=Y[F]; cen=P.mean(1); Cv=C[F].astype(float); Cm=Cv.mean(1)
nn=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); nn/=np.linalg.norm(nn,axis=1)[:,None]+1e-30
ch=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
remove=np.zeros(len(F),bool); soups=[]
# --- old clocks (4 components of 21782 faces)
pk=np.rint(Y/1e-6).astype(np.int64); _,pid=np.unique(pk,axis=0,return_inverse=True); pid=pid.ravel(); G=pid[F]; nv=pid.max()+1
A=sp.coo_matrix((np.ones(3*len(G)),(np.r_[G[:,0],G[:,1],G[:,2]],np.r_[G[:,1],G[:,2],G[:,0]])),shape=(nv,nv)); nc,lab=connected_components(A,directed=False)
fl=lab[G[:,0]]; cnt=np.bincount(fl); big=np.nonzero(cnt==21782)[0]; print('old clock comps',len(big))
assert len(big)==4
for c in big: remove|=(fl==c)
# --- loggia / ground
li=np.load('loggia_idx.npy'); remove[li]=True; soups.append(np.load('loggia_soup.npz'))
gi=np.load('ground_idx.npy'); remove[gi]=True; soups.append(np.load('ground_soup.npz'))
# --- roundel rings: pale buff
low=(cen[:,2]<0.8)&(cen[:,2]>0.3)
tan=low&(Cm[:,0]>140)&(Cm[:,0]-Cm[:,2]>55)&(Cm[:,1]>100)&~remove
print('roundel ring faces',tan.sum())
lum=Cm[tan].mean(1); rc=np.clip(np.array([208.,184.,142.])[None]*(1+0.35*(lum/lum.mean()-1))[:,None],0,255)
remove|=tan; soups.append({'P':P[tan],'C':np.repeat(rc[:,None,:],3,1)})
# --- roof deck: limestone paving colour
deck=(abs(cen[:,2]-0.9275)<0.004)&(nn[:,2]>0.9)&(ch>0.34)&(ch<0.72)&~remove
print('deck faces',deck.sum(),'old colour',Cm[deck].mean(0).round())
dc=np.array([188.,182.,170.])
remove|=deck; soups.append({'P':P[deck],'C':np.repeat(np.tile(dc,(deck.sum(),1))[:,None,:],3,1)})
# --- base course around the shaft
bv,bf=basecourse.build(); soups.append({'P':bv[bf],'C':np.tile(np.array([206.,198.,182.]),(len(bf),3,1))})
# --- new clocks
soups.append(np.load('clocks_soup2.npz'))
base={'V':Y,'C':C,'F':F[~remove]}
V,Cc,Ff=comb.combine(base,soups); print('combined',len(V),len(Ff),round(time.time()-t0))
Vn,Cn,Fn=weld(V,Cc,Ff); print('welded',len(Vn),len(Fn),round(time.time()-t0))
Vn,Cn,Fn,_=tjunction_repair2(Vn,Cn,Fn,tol=3e-6); Fn=cleanup(Vn,Fn)
for r in range(3): Vn,Cn,Fn,_=tjunction_repair2(Vn,Cn,Fn,tol=1e-5); Fn=cleanup(Vn,Fn)
print('after T-repair',len(Fn),round(time.time()-t0))
# stitch slits, weld again, fill small holes
Vn,nmv=snap_boundary(Vn,Fn,tol=2e-5); print('snapped',nmv)
Vn,Cn,Fn=compact(Vn,Cn,Fn)
Vn,Cn,Fn=weld(Vn,Cn,Fn)
Vn,Cn,Fn,_=tjunction_repair2(Vn,Cn,Fn,tol=1e-5); Fn=cleanup(Vn,Fn)
Vn,Cn,Fn,nf,ns=fill_holes(Vn,Cn,Fn); print('holes filled',nf,'skipped',ns)
a=Vn[Fn]; area=0.5*np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1); Fn=Fn[area>1e-14]
Vn,Cn,Fn=compact(Vn,Cn,Fn)
print('signed volume',signed_volume(Vn,Fn),'verts',len(Vn),'faces',len(Fn),round(time.time()-t0))
np.savez('final_local2.npz',V=Vn,C=Cn,F=Fn)
R,ce2=frame(); Xw=Vn@R+ce2
write_ply(OUT,Xw,Cn,Fn); print('wrote',OUT)
