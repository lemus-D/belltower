"""Stage 2: close the plaza floor, bridge the base-roof deck to the shaft, fill the belfry deck, fill tiny holes, repaint sky-coloured vertices."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
import scipy.sparse as sp
from scipy.spatial import Delaunay
d=np.load('cache/s1.npz'); Y,C,F=d['Y'].copy(),d['C'].copy(),d['F'].copy()
nv0=len(Y)
loops=boundary_loops(F,len(Y)); print('loops',len(loops))
def mono(L):
    P=Y[L]; a=np.arctan2(P[:,1],P[:,0]); da=np.diff(np.concatenate([a,a[:1]])); da=(da+np.pi)%(2*np.pi)-np.pi
    return (da>=-1e-6).mean(), (da<=1e-6).mean()
new_tris=[]; newV=[]; newC=[]
def add_vertex(p,c):
    newV.append(p); newC.append(c); return nv0+len(newV)-1
Ls=[len(l) for l in loops]
# ---- 1. floor
subs=split_pinches([l for l in loops if len(l)>3000][0]); subs.sort(key=len)
print('ground sub-loops',[len(x) for x in subs])
gl=subs[-1]; print('ground loop',len(gl),mono(gl))
for sl in subs[:-1]:
    if len(sl)<=400: pending_small=new_tris.extend(fill_loop(Y,sl))
P=Y[gl]; HB=-0.15
sgn=loop_orient_sign(P[:,:2])
ring=[]; col=C[gl].mean(0).astype(np.uint8)
n_ring=700; ang=np.linspace(-np.pi,np.pi,n_ring,endpoint=False)
# ring at 0.55 * boundary radius (per-angle envelope)
ids,aa=ccw_sorted(gl,P)
rr=np.hypot(P[:,0],P[:,1]); order=np.argsort(np.arctan2(P[:,1],P[:,0])); aa_s=np.arctan2(P[:,1],P[:,0])[order]; rr_s=rr[order]
rint=np.interp(ang,aa_s,rr_s,period=2*np.pi)
rids=[add_vertex(np.array([0.55*r*np.cos(a),0.55*r*np.sin(a),HB],np.float32),col) for r,a in zip(rint,ang)]
Y=np.concatenate([Y,np.array(newV,np.float32)]); C=np.concatenate([C,np.array(newC,np.uint8)]); newV.clear(); newC.clear(); nv0=len(Y)
new_tris+=bridge(Y,gl,rids)
# boundary of the strip is the ring; fan to centre
cen_id=nv0; Y=np.concatenate([Y,np.array([[0,0,HB]],np.float32)]); C=np.concatenate([C,col[None]]); nv0=len(Y)
for k in range(n_ring):
    a,b=rids[k],rids[(k+1)%n_ring]
    new_tris.append((b,a,cen_id))
# ---- 2. deck: base roof rim <-> shaft bottom
cand=[l for l in loops if 0.88<Y[l][:,2].mean()<1.0 and len(l)>500]
cand.sort(key=lambda l:np.hypot(*Y[l][:,:2].T).mean())
S_=max(split_pinches(cand[0]),key=len); A_=max(split_pinches(cand[1]),key=len); print('deck loops',len(S_),len(A_),mono(S_),mono(A_))
new_tris+=bridge(Y,A_,S_)
# ---- 3. belfry deck: Delaunay on loop vertices
bl=[l for l in loops if 4.5<Y[l][:,2].mean()<4.8 and len(l)>150]; print('belfry deck loops',[len(l) for l in bl])
ids=np.array(sum(bl,[])); P=Y[ids]; r=np.hypot(P[:,0],P[:,1]); th=np.arctan2(P[:,1],P[:,0])
inner=r<0.30; outer=~inner
def env(sel):
    o=np.argsort(th[sel]); return th[sel][o],r[sel][o]
ti,ri=env(inner); to,ro=env(outer)
tri=Delaunay(P[:,:2]); T=tri.simplices
cen=P[T].mean(1); cr=np.hypot(cen[:,0],cen[:,1]); ct=np.arctan2(cen[:,1],cen[:,0])
Rin=np.interp(ct,ti,ri,period=2*np.pi); Rout=np.interp(ct,to,ro,period=2*np.pi)
el=np.max(np.linalg.norm(P[T]-P[T][:,[1,2,0]],axis=2),axis=1)
keep=(cr>Rin+0.004)&(cr<Rout-0.004)&(el<0.12)
T=ids[T[keep]]; print('belfry deck tris',len(T))
# orient up (deck seen from above): normal z>0
nz=np.cross(Y[T[:,1]]-Y[T[:,0]],Y[T[:,2]]-Y[T[:,0]])[:,2]
T=np.where((nz<0)[:,None],T[:,::-1],T)
new_tris+=[tuple(t) for t in T]
# ---- assemble & orientation consistency fix for floor fan
F=np.concatenate([F,np.array(new_tris,np.int32)])
Q=Y[F]; ar=np.linalg.norm(np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=1)
F=F[(ar>1e-14)&(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
ui,uj,cnt=undirected(F,len(Y)); print('undirected edges',len(ui),'non-manifold (>2):',(cnt>2).sum(),flush=True)
np.savez('cache/s2a.npz',Y=Y,C=C,F=F)
loops=boundary_loops(F,len(Y)); Ls=sorted([len(l) for l in loops])[::-1]; print('loops after big fills',len(loops),Ls[:12])
