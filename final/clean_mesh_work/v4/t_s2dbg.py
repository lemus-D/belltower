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
sub_ids=set(id(x) for x in subs)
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
    if len(l)<8 or id(l) in sub_ids or l is gl: continue
    P=Y[l]; zr=np.ptp(P[:,2]); zm=P[:,2].mean()
    if (3.8<zm<4.5 and len(l)>=20) or (zr<0.14 and len(l)>=10 and zm<0.6 and not (ls&set(l))):
        T=fill_planar(l); new_tris+= [tuple(t) for t in T]; nfill+=1

nt=np.array(new_tris,np.int32)
Fb=F
import collections
ui,uj,c=undirected(np.concatenate([F,nt]),len(Y))
bad=np.nonzero(c>2)[0]; print('nm',len(bad))
P=(Y[ui[bad]]+Y[uj[bad]])/2
print(np.histogram(P[:,2],bins=[-0.3,-0.1,0,0.5,0.8,1.0,2,4,5])[0])
ui2,uj2,c2=undirected(F,len(Y)); print('nm before fills',(c2>2).sum())
# which new tri sets
