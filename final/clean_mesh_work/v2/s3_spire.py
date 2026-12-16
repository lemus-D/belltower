"""Stage 3: replace the lumpy MVS spire (h above the cornice) by a clean closed circular cone + finial, welded to the cupola cornice."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
from scipy.spatial import cKDTree
d=np.load('cache/s2.npz'); Y,C,F=d['Y'],d['C'],d['F']
d1=np.load('cache/s1.npz'); Y1,C1=d1['Y'],d1['C']      # original geometry + original colours (sky not yet repainted)
HC=5.46
# ---- fit the cone to non-sky spire points
Cf=C1.astype(np.int16); sky1=(Cf[:,2]>Cf[:,0]+14)&(Cf.sum(1)>420)
h1=Y1[:,2]; sel=(h1>5.48)&(h1<6.05)&(np.hypot(Y1[:,0],Y1[:,1])<0.4)&~sky1
P=Y1[sel]
# axis: per-slice centre by circle fit (algebraic) on non-sky points
cs=[]; hs=[]
for h0 in np.arange(5.50,6.00,0.05):
    m=(P[:,2]>=h0)&(P[:,2]<h0+0.05)
    if m.sum()<300: continue
    Q=P[m]; A=np.c_[2*Q[:,0],2*Q[:,1],np.ones(len(Q))]; b=Q[:,0]**2+Q[:,1]**2
    sol=np.linalg.lstsq(A,b,rcond=None)[0]; cs.append(sol[:2]); hs.append(h0+0.025)
cs=np.array(cs); hs=np.array(hs); print('slice centres',cs.round(4).tolist())
px=np.polyfit(hs,cs[:,0],1); py=np.polyfit(hs,cs[:,1],1)
cx=lambda h:np.polyval(px,h); cy=lambda h:np.polyval(py,h)
rr=np.hypot(P[:,0]-cx(P[:,2]),P[:,1]-cy(P[:,2]))
bh=[];br=[]
for h0 in np.arange(5.50,6.02,0.03):
    m=(P[:,2]>=h0)&(P[:,2]<h0+0.03)
    if m.sum()<100: continue
    bh.append(h0+0.015); br.append(np.median(rr[m]))
k,r0=np.polyfit(bh,br,1); print('cone fit r = %.4f + %.4f h  -> apex h %.3f'%(r0,k,-r0/k))
rc=lambda h:r0+k*h
print('r at cut',rc(HC))
# ---- cut
h=Y[:,2]; keepf=~(h[F]>HC).any(1)
Ycut,Ccut,Fcut,idx=compact(Y,C,F,keepf)
loops=boundary_loops(Fcut,len(Ycut))
cand=[l for l in loops if len(l)>100 and Ycut[l][:,2].mean()>5.3]
print('candidate foot loops',[(len(l),Ycut[l][:,2].mean().round(3)) for l in cand])
foot=max(cand,key=len)
Pf=Ycut[foot]
# snap the foot loop to the ideal ring
ph=np.arctan2(Pf[:,1]-cy(HC),Pf[:,0]-cx(HC))
Ycut=Ycut.copy()
Ycut[foot,0]=cx(HC)+rc(HC)*np.cos(ph); Ycut[foot,1]=cy(HC)+rc(HC)*np.sin(ph); Ycut[foot,2]=HC
cen=(cx(HC),cy(HC))
# ---- build cone rings (list of (h, r, n))
rings=[]
H1=6.15; dh=0.004
hh=np.arange(HC+dh,H1+1e-6,dh)
for x in hh:
    n=int(np.clip(round(2*np.pi*rc(x)/0.0035),40,512)); rings.append((x,rc(x),n))
rf=0.016; rings.append((H1+0.002,rf,48))
for x in np.linspace(H1+0.012,6.19,4): rings.append((x,rf,48))
rings.append((6.20,0.009,48))
apex=(6.228,)
V=[];ring_ids=[]
nv0=len(Ycut)
for (x,r,n) in rings:
    ang=np.linspace(0,2*np.pi,n,endpoint=False)+0.37*len(ring_ids)  # twist ok
    ids=nv0+len(V)+np.arange(n)
    for a in ang: V.append((cx(x)+r*np.cos(a),cy(x)+r*np.sin(a),x))
    ring_ids.append(list(ids))
V.append((cx(apex[0]),cy(apex[0]),apex[0])); apex_id=nv0+len(V)-1
Vn=np.array(V,np.float32)
Yall=np.concatenate([Ycut,Vn]); 
# colour: from non-sky spire vertices of the original M
tree_pts=Y1[(h1>5.40)&~sky1&(np.hypot(Y1[:,0]-cx(h1),Y1[:,1]-cy(h1))<0.34)]; tree_col=C1[(h1>5.40)&~sky1&(np.hypot(Y1[:,0]-cx(h1),Y1[:,1]-cy(h1))<0.34)]
tr=cKDTree(tree_pts); dd,ii=tr.query(Vn[:-1],k=24)
cone_col=tree_col[ii].astype(np.float32).mean(1)
# lightly smooth along height to hide per-vertex speckle
cone_col=np.clip(cone_col,0,255).astype(np.uint8)
fin=(Vn[:-1,2]>H1)
cone_col[fin]=(98,138,118)
Call=np.concatenate([Ccut,cone_col,np.array([[98,138,118]],np.uint8)])
# ---- triangles: foot loop -> ring 0 (orientation from M), then ring strips with outward test
fa=loop_orient_sign(Yall[foot][:,:2]-np.array(cen)[None])>0   # family fixed by the foot loop (consistent with M)
tris=bridge(Yall,foot,ring_ids[0],cen,famY=fa)
T=[]
for a,b in zip(ring_ids[:-1],ring_ids[1:]):
    T+=bridge(Yall,a,b,cen,famY=fa)
n_=len(ring_ids[-1])
for k in range(n_):
    p,q=ring_ids[-1][k],ring_ids[-1][(k+1)%n_]
    T.append((q,p,apex_id) if fa else (p,q,apex_id))
T=np.array(T,np.int32)
Q=Yall[T]; nrm=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]); ctr=Q.mean(1)
rad=np.c_[ctr[:,0]-cx(ctr[:,2]),ctr[:,1]-cy(ctr[:,2]),np.zeros(len(T))]
print('cone tris outward fraction (radial test, wall only)',np.mean(((nrm*rad).sum(1)>0)[np.abs(nrm[:,2])<0.9*np.linalg.norm(nrm,axis=1)]))
Fn=np.concatenate([Fcut,np.array(tris,np.int32),T])
np.savez('cache/s3.npz',Y=Yall,C=Call,F=Fn)
import open3d as o3d
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Yall.astype(np.float64)),o3d.utility.Vector3iVector(Fn))
print('edge manifold',m.is_edge_manifold(),'vertex manifold',m.is_vertex_manifold(),'orientable',m.is_orientable())
write_ply('s3_test_tf.ply',Yall,Call,Fn)
