"""v3 stage 2: floor, FLAT arcade roof deck (constrained Delaunay, no fan), belfry arch back panels, planar holes, clip at the belfry cornice (ZB),
cap the inner loops of the clip, sky-colour repaint.  s1 cache is reused from v2 (same M cleanup)."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, scipy.sparse as sp, triangle as tr, trimesh
from meshlib import *
from shapely.geometry import Polygon, Point
from scipy.spatial import cKDTree
ZB=4.545; ZDK=0.93
STONE=np.array([176,168,154],np.uint8)
d=np.load('../v2/cache/s1.npz'); Y,C,F=d['Y'].copy(),d['C'].copy(),d['F'].copy()
nv0=len(Y); newV=[];newC=[]
def addv(p,c): newV.append(p); newC.append(c); return nv0+len(newV)-1
def loop_edges(l): return [(l[i],l[(i+1)%len(l)]) for i in range(len(l))]
def orient_to_loops(T,loops_dir):
    """flip all triangles T (Nx3) if that makes more of their edges the reverse of the given directed boundary edges"""
    D=set(loops_dir); fw=bw=0
    for t in T:
        for k in range(3):
            e=(int(t[k]),int(t[(k+1)%3])); fw+=(e[1],e[0]) in D; bw+=e in D
    return T if fw>=bw else T[:,::-1]
new_tris=[]
loops=boundary_loops(F,len(Y)); print('loops',len(loops),flush=True)
# ---------- 1. floor (as v2)
subs=split_pinches([l for l in loops if len(l)>3000][0]); subs.sort(key=len)
gl=subs[-1]
for sl in subs[:-1]:
    if len(sl)<=400: new_tris.extend(fill_loop(Y,sl))
P=Y[gl]; HB=-0.15; col=C[gl].mean(0).astype(np.uint8)
n_ring=700; ang=np.linspace(-np.pi,np.pi,n_ring,endpoint=False)
rr=np.hypot(P[:,0],P[:,1]); order=np.argsort(np.arctan2(P[:,1],P[:,0])); aa_s=np.arctan2(P[:,1],P[:,0])[order]; rr_s=rr[order]
rint=np.interp(ang,aa_s,rr_s,period=2*np.pi)
rids=[addv(np.array([0.55*r*np.cos(a),0.55*r*np.sin(a),HB],np.float32),col) for r,a in zip(rint,ang)]
Y=np.concatenate([Y,np.array(newV,np.float32)]); C=np.concatenate([C,np.array(newC,np.uint8)]); newV.clear(); newC.clear(); nv0=len(Y)
new_tris+=bridge(Y,gl,rids)
cen_id=nv0; Y=np.concatenate([Y,np.array([[0,0,HB]],np.float32)]); C=np.concatenate([C,col[None]]); nv0=len(Y)
for k in range(n_ring): new_tris.append((rids[(k+1)%n_ring],rids[k],cen_id))
sub_vs=set(v for x in subs for v in x)
# ---------- 2. flat arcade roof deck
cand=[l for l in loops if 0.88<Y[l][:,2].mean()<1.0 and len(l)>500]; cand.sort(key=lambda l:np.hypot(*Y[l][:,:2].T).mean())
S_=max(split_pinches(cand[0]),key=len); A_=max(split_pinches(cand[1]),key=len)
Y[S_,2]=ZDK; Y[A_,2]=ZDK
pa=Polygon(Y[A_][:,:2]); ps=Polygon(Y[S_][:,:2]); assert pa.is_valid and ps.is_valid
nA,nS=len(A_),len(S_)
V2=np.concatenate([Y[A_][:,:2],Y[S_][:,:2]]).astype(np.float64)
seg=np.array([[i,(i+1)%nA] for i in range(nA)]+[[nA+i,nA+(i+1)%nS] for i in range(nS)])
r_=tr.triangulate(dict(vertices=V2,segments=seg,holes=np.array(ps.representative_point().coords)),'pa0.00012')
Vd=r_['vertices']; Td=r_['triangles']; ex=Vd[len(V2):]
ids_loop=np.array(A_+S_)
dk_new=np.arange(len(ex))+nv0
Y=np.concatenate([Y,np.c_[ex,np.full(len(ex),ZDK)].astype(np.float32)]); C=np.concatenate([C,np.tile(STONE,(len(ex),1))]); nv0=len(Y)
mp=np.concatenate([ids_loop,dk_new]); T=mp[Td]
T=orient_to_loops(T,loop_edges(A_)+loop_edges(S_)); new_tris+= [tuple(t) for t in T]
print('deck tris',len(T),'extra verts',len(ex),flush=True)
deck_lo=int(dk_new[0]); deck_hi=int(dk_new[-1])
# ---------- 3. belfry back panels + planar holes (CDT on the best-fit plane; fall back to ear clipping)
def fill_planar(l):
    Pl=Y[l].astype(np.float64); c=Pl.mean(0); u,s,vt=np.linalg.svd(Pl-c); ex_,ey_=vt[0],vt[1]
    q=np.c_[(Pl-c)@ex_,(Pl-c)@ey_]; n=len(l)
    try:
        poly=Polygon(q)
        if not poly.is_valid: raise ValueError
        sg=np.array([[i,(i+1)%n] for i in range(n)])
        r=tr.triangulate(dict(vertices=q,segments=sg),'p')
        if len(r['vertices'])!=n: raise ValueError
        T=np.array(l)[r['triangles']]
        cc=q[r['triangles']].mean(1); inside=np.array([poly.contains(Point(p)) for p in cc]); T=T[inside]
        return orient_to_loops(T,loop_edges(l))
    except Exception:
        return np.array(fill_loop(Y,l),np.int64)
nfill=0; ls=set(ids_loop.tolist())
for l in loops:
    if len(l)<8 or (sub_vs&set(l)) or Y[l][:,2].mean()<-0.12: continue
    P=Y[l]; zr=np.ptp(P[:,2]); zm=P[:,2].mean()
    if (3.8<zm<4.5 and len(l)>=20) or (zr<0.14 and len(l)>=10 and zm<0.6 and not (ls&set(l))):
        T=fill_planar(l); new_tris+= [tuple(t) for t in T]; nfill+=1
print('planar/back-panel loops filled',nfill,flush=True)
F=np.concatenate([F,np.array(new_tris,np.int32)])
Q=Y[F]; ar=np.linalg.norm(np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=1)
F=F[(ar>1e-14)&(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
ui,uj,cnt=undirected(F,len(Y)); print('non-manifold edges',(cnt>2).sum(),'boundary edges',(cnt==1).sum(),flush=True)
# ---------- 4. tiny holes (<0.10 perimeter) ear clipped
loops=boundary_loops(F,len(Y)); tris=[]; nf=0
for l in loops:
    P=Y[l]; per=np.linalg.norm(P-np.roll(P,1,0),axis=1).sum()
    if per<0.10 and 3<=len(l)<=80: tris+=fill_loop(Y,l); nf+=1
if tris: F=np.concatenate([F,np.array(tris,np.int32)])
print('tiny holes',nf,flush=True)
# ---------- 5. clip at ZB (keep z<=ZB), exact plane cut
zmax=Y[F,2].max(1); zmin=Y[F,2].min(1)
low=F[zmax<=ZB]; mix=F[(zmin<ZB)&(zmax>ZB)]
u=np.unique(mix); rm=-np.ones(len(Y),np.int64); rm[u]=np.arange(len(u))
Vs,Fs,_=trimesh.intersections.slice_faces_plane(Y[u].astype(np.float64),rm[mix],np.array([0,0,-1.0]),np.array([0,0,ZB]))
Fs=np.asarray(Fs); print('slice',len(Vs),len(Fs),Vs[:,2].max() if len(Vs) else None,flush=True)
tr_=cKDTree(Y[u].astype(np.float64)); dd,ii=tr_.query(Vs); isorig=dd<1e-9
vid=np.where(isorig,u[ii],-1); newm=~isorig
Vn=np.round(Vs[newm],6); uq,inv=np.unique(Vn,axis=0,return_inverse=True); inv=inv.ravel()
vid[newm]=inv+len(Y)
_,jj=tr_.query(uq); Cnew=C[u[jj]]
Y=np.concatenate([Y,uq.astype(np.float32)]); C=np.concatenate([C,Cnew]); F=np.concatenate([low,vid[Fs]]).astype(np.int32)
Y[len(Y)-len(uq):,2]=ZB
# deck vertex ids must survive compaction -> carry a flag array
isdeck=np.zeros(len(Y),bool); isdeck[deck_lo:deck_hi+1]=True; isdeck[ids_loop]=True
Y,C,F,old=compact(Y,C,F); isdeck=isdeck[old]
n,lab=components(F,len(Y)); cnt=np.bincount(lab[F[:,0]],minlength=n); big=np.nonzero(cnt>0.001*len(F))[0]
Y,C,F,old=compact(Y,C,F,np.isin(lab[F[:,0]],big)); isdeck=isdeck[old]
print('after clip: verts',len(Y),'tris',len(F),'components kept',len(big),'of',n,flush=True)
loops=boundary_loops(F,len(Y)); topl=[l for l in loops if np.abs(Y[l][:,2]-ZB).max()<1e-5]
areas=[Polygon(Y[l][:,:2]).area if len(l)>3 else 0 for l in topl]
print('loops at ZB',[(len(l),round(a,4)) for l,a in zip(topl,areas)],flush=True)
iout=int(np.argmax(areas)); nin=0
for k,l in enumerate(topl):
    if k==iout: continue
    T=fill_planar(l); F=np.concatenate([F,np.array(T,np.int32)]); nin+=1
print('inner clip loops capped',nin)
np.save('cache/outer_loop.npy',np.array(topl[iout],np.int64))
# ---------- 6. sky-coloured vertex repaint (as v2)
nv=len(Y); i,j=adjacency(F,nv); A=sp.csr_matrix((np.ones(len(i),np.float32),(i,j)),shape=(nv,nv))
Cf=C.astype(np.int16); h=Y[:,2]; cheb=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
sky=(Cf[:,2]>Cf[:,0]+14)&(Cf.sum(1)>420); clock=(h>2.9)&(h<3.75)&(np.minimum(abs(Y[:,0]),abs(Y[:,1]))<0.22); sky&=~clock   # clock faces only (not the corner edges: white seam at the corners)
s=sky.astype(np.float32)
for _ in range(2): s=((A@s)>0)|(s>0); s=s.astype(np.float32)
sky=s>0; print('sky verts',sky.sum())
known=(~sky).astype(np.float32); Cc=C.astype(np.float32)*known[:,None]
for it in range(120):
    cnt=A@known; acc=A@Cc; upd=(known==0)&(cnt>0)
    if not upd.any(): break
    Cc[upd]=acc[upd]/cnt[upd,None]; known[upd]=1; Cc=Cc*known[:,None]
C2=np.clip(Cc,0,255).astype(np.uint8); C2[known==0]=C[known==0]
C2[isdeck&(h>0.9)&(h<0.96)&(np.hypot(Y[:,0],Y[:,1])>0.40)]=STONE   # limestone deck (rim loop vertices too)
np.savez('cache/s2.npz',Y=Y,C=C2,F=F,isdeck=isdeck)
ui,uj,cnt=undirected(F,len(Y)); print('s2 saved verts',len(Y),'tris',len(F),'boundary edges',(cnt==1).sum(),'nonmanifold',(cnt>2).sum())
