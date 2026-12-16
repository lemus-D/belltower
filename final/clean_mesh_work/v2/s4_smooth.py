"""Stage 4: cleanup, feature-preserving (bilateral, normal-guided) smoothing with per-region strength, soft plane-snap of the four shaft walls, colour denoise."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
import open3d as o3d, scipy.sparse as sp
d=np.load('cache/s3.npz'); Y,C,F=d['Y'].astype(np.float32),d['C'],d['F']
ncone=int(d['ncone']) if 'ncone' in d else 0
nv=len(Y)
# ---------- cleanup
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y.astype(np.float64)),o3d.utility.Vector3iVector(F))
m.remove_duplicated_triangles(); m.remove_degenerate_triangles(); m.remove_non_manifold_edges(); m.remove_unreferenced_vertices()
F=np.asarray(m.triangles).astype(np.int32); Yc=np.asarray(m.vertices).astype(np.float32)
if len(Yc)!=nv:
    from scipy.spatial import cKDTree
    _,i=cKDTree(Y).query(Yc); C=C[i]; Y=Yc; nv=len(Y)
n,lab=components(F,nv); cnt=np.bincount(lab[F[:,0]],minlength=n); big=np.nonzero(cnt>0.0005*len(F))[0]
print('components',n,'kept',len(big),flush=True)
Y,C,F,_=compact(Y,C,F,np.isin(lab[F[:,0]],big)); nv=len(Y)
h=Y[:,2]
cone=(h>5.455)&(np.hypot(Y[:,0],Y[:,1])<0.3)   # analytic cone: frozen
lam=np.full(nv,0.55,np.float32)
lam[h<0.0]=0.4; lam[(h>=0)&(h<1.0)]=0.5; lam[(h>=1.0)&(h<3.85)]=0.6; lam[(h>=3.85)&(h<4.7)]=0.4; lam[(h>=4.7)]=0.3
lam[cone]=0
ei,ej=adjacency(F,nv)
NIT=int(sys.argv[1]) if len(sys.argv)>1 else 14; SIG=0.03
for it in range(NIT):
    N=vertex_normals(Y,F)
    dd=np.zeros(len(ei),np.float32); 
    for k in range(3): dd+= (Y[ej,k]-Y[ei,k])*N[ei,k]
    cs=np.zeros(len(ei),np.float32)
    for k in range(3): cs+=N[ei,k]*N[ej,k]
    w=np.exp(-(1-cs)/SIG).astype(np.float32)
    num=np.bincount(ei,weights=w*dd,minlength=nv); den=np.bincount(ei,weights=w,minlength=nv)+1e-9
    Y=(Y+(lam*(num/den)).astype(np.float32)[:,None]*N).astype(np.float32)
    print('it',it,'mean move',np.abs(lam*(num/den)).mean(),flush=True)
del ei,ej,dd,cs,w
# ---------- cupola cornice: the rim is a surface of revolution -> regularise radius per height band (side walls only)
N=vertex_normals(Y,F); h=Y[:,2]; AX=np.array([0.0035,-0.0130],np.float32)
rv=np.hypot(Y[:,0]-AX[0],Y[:,1]-AX[1]); ph=np.arctan2(Y[:,1]-AX[1],Y[:,0]-AX[0])
band=(h>5.27)&(h<5.455)&(rv>0.215)&(np.abs(N[:,2])<0.6)
bins=np.floor(h/0.008).astype(int); rs=rv.copy()
for b in np.unique(bins[band]):
    m=band&(bins==b)
    if m.sum()>40: rs[m]=0.35*rv[m]+0.65*np.median(rv[m])
Y[band,0]=AX[0]+rs[band]*np.cos(ph[band]); Y[band,1]=AX[1]+rs[band]*np.sin(ph[band]); print('cornice regularised',int(band.sum()),flush=True)
# ---------- soft plane snap of the shaft walls
N=vertex_normals(Y,F); h=Y[:,2]
CL=0.0
# clock centres: brightest whitish vertices on the shaft per face
Cf=C.astype(np.int16); white=(Cf.sum(1)>560)&(np.ptp(Cf,axis=1)<40)
snap_stats={}; nodespeckle=np.zeros(nv,bool)
for ax,sg in ((0,1),(0,-1),(1,1),(1,-1)):
    t_ax=1-ax
    wall=(h>1.05)&(h<3.80)&(np.abs(N[:,ax]*sg)>0.9)&(np.abs(Y[:,ax]-sg*0.345)<0.03)&(np.abs(Y[:,t_ax])<0.33)
    # clock centre (in-face coordinate t and height) from white vertices
    cw=wall&white&(h>2.9)&(h<3.7)
    if cw.sum()>50: ct,chh=np.median(Y[cw,t_ax]),np.median(h[cw])
    else: ct,chh=0.0,3.3
    cdist=np.hypot(Y[:,t_ax]-ct,h-chh); clockzone=(cdist<0.24); nodespeckle|=(cdist<0.26)&(np.abs(Y[:,ax]-sg*0.345)<0.05)
    cw_w=0.3+0.7*smoothstep(0.20,0.28,cdist)   # soft fade so the clock disc keeps (most of) its relief with no crease
    idx=np.nonzero(wall)[0]
    A_=np.c_[np.ones(len(idx)),Y[idx,t_ax],h[idx]]; b_=Y[idx,ax]*sg
    wt=np.ones(len(idx)); 
    for _ in range(12):
        sol=np.linalg.lstsq(A_*wt[:,None],b_*wt,rcond=None)[0]
        r=b_-A_@sol; s=1.4826*np.median(np.abs(r))+1e-6; u=r/(4.685*max(s,0.0015)); wt=np.where(np.abs(u)<1,(1-u*u)**2,0)
    sigma=1.4826*np.median(np.abs(r[wt>0.5]))
    plane=lambda t,hh: sol[0]+sol[1]*t+sol[2]*hh
    res=Y[:,ax]*sg-plane(Y[:,t_ax],h)
    t0,t1=max(1.5*sigma,0.0012),max(4.5*sigma,0.005)
    g=smoothstep(t0,t1,np.abs(res))
    g=np.where(np.abs(res)>0.03,1.0,g)
    # blend in/out along height so the snap fades near the arcade roof / belfry
    fade=smoothstep(1.02,1.12,h)*(1-smoothstep(3.74,3.84,h))
    wgt=np.where(wall,cw_w,0.0)*fade*(1-g)
    Y[:,ax]=(Y[:,ax]*sg-wgt*res)*sg
    print('wall',ax,sg,'plane t-slope %.4f h-slope %.4f offset %.4f'%(sol[1],sol[2],sol[0]),'sigma %.5f'%sigma,'snapped',int((wgt>0.5).sum()),'clock',round(float(ct),3),round(float(chh),3),flush=True)
# ---------- colour: edge-preserving neighbour average (keeps numerals / mortar contrast), spire cone untouched
ei,ej=adjacency(F,nv)
Cc=C.astype(np.float32); frozen=(h>5.455)&(np.hypot(Y[:,0],Y[:,1])<0.3)
lum=lambda c:c@np.array([0.3,0.55,0.15],np.float32)
for it in range(2):
    L=lum(Cc); dl=L[ei]-L[ej]
    br=np.bincount(ei,weights=(dl>22).astype(np.float32),minlength=nv); dk=np.bincount(ei,weights=(dl<-22).astype(np.float32),minlength=nv)
    deg=np.bincount(ei,minlength=nv).astype(np.float32)
    spk=((br>=0.8*deg)|(dk>=0.8*deg))&~nodespeckle&~((h>5.455)&(np.hypot(Y[:,0],Y[:,1])<0.3))
    mean=np.stack([np.bincount(ei,weights=Cc[ej,k],minlength=nv) for k in range(3)],1)/np.maximum(deg,1)[:,None]
    Cc[spk]=mean[spk]; print('despeckled',int(spk.sum()),flush=True)
for it in range(2):
    diff=np.abs(Cc[ei]-Cc[ej]).sum(1); w=np.exp(-(diff/45.0)**2).astype(np.float32)
    acc=np.stack([np.bincount(ei,weights=w*Cc[ej,k],minlength=nv) for k in range(3)],1); den=np.bincount(ei,weights=w,minlength=nv)
    Cn=(Cc+acc)/(1+den[:,None]); Cc=np.where(frozen[:,None],Cc,Cn).astype(np.float32)
C=np.clip(Cc,0,255).astype(np.uint8)
np.savez('cache/s4.npz',Y=Y,C=C,F=F)
write_ply('s4_test_tf.ply',Y,C,F); print('saved',len(Y),len(F))
