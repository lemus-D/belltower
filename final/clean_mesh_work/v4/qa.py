import sys; sys.path.insert(0,'.')
import numpy as np, open3d as o3d
from common2 import *; from meshlib import *
W_='C:/Colmap/belltower_proj/final/clean_mesh_work/'
R,ce2=frame(); X,C,F=read_mesh(W_+'bell_tower_mesh_clean_v3.ply'); Y=((X.astype(np.float64)-ce2)@R.T).astype(np.float32)
print('verts',len(Y),'tris',len(F),'top z',Y[:,2].max(),'floor z',Y[:,2].min())
hdr=open(W_+'bell_tower_mesh_clean_v3.ply','rb').read(400).decode(errors='ignore'); print(hdr.split('end_header')[0].replace('\n',' | '))
n,lab=components(F,len(Y)); print('components',n)
ui,uj,c=undirected(F,len(Y)); print('edges',len(ui),'nonmanifold',(c>2).sum(),'boundary',(c==1).sum())
E=edges_of(F); k=E[:,0].astype(np.int64)*len(Y)+E[:,1]; _,cc=np.unique(k,return_counts=True); print('same-direction duplicate (orientation conflict) edges',(cc>1).sum())
loops=boundary_loops(F,len(Y)); L=sorted([len(l) for l in loops])[::-1]; print('boundary loops',len(loops),L[:10])
# loops by height
hs=np.array([Y[l][:,2].mean() for l in loops]); ls=np.array([len(l) for l in loops])
for a,b in ((-1,0),(0,0.6),(0.6,3.8),(3.8,4.6),(4.6,7)): m=(hs>=a)&(hs<b); print('  loops z %.1f..%.1f: %d loops, %d edges'%(a,b,m.sum(),ls[m].sum()))
Q=Y[F]; ar=np.linalg.norm(np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=1)/2; print('degenerate (area<1e-10)',(ar<1e-10).sum())
e=np.stack([np.linalg.norm(Q[:,i]-Q[:,(i+1)%3],axis=1) for i in range(3)],1); asp=e.max(1)**2/(ar*2*1.1547+1e-20); print('aspect>30',(asp>30).sum(),'aspect>100',(asp>100).sum())
print('edge length pct (1,50,99)',np.percentile(e.ravel(),[1,50,99]).round(4))
Nf=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]); sh=(Q[:,:,2].mean(1)>1.5)&(Q[:,:,2].mean(1)<3.0); cen=Q.mean(1)
print('outward frac shaft faces',np.mean((Nf[sh,:2]*cen[sh,:2]).sum(1)>0).round(4))
L_=C.astype(float).sum(1); print('near-white verts',(L_>720).sum(),'near-black verts',(L_<45).sum())
# adjacent-face folds
nf=Nf/ (np.linalg.norm(Nf,axis=1,keepdims=True)+1e-20)
# face adjacency via shared edges
fa=np.tile(np.arange(len(F)),3); a=np.concatenate([F[:,0],F[:,1],F[:,2]]).astype(np.int64); b=np.concatenate([F[:,1],F[:,2],F[:,0]]).astype(np.int64)
key=np.minimum(a,b)*len(Y)+np.maximum(a,b); o=np.argsort(key); ks=key[o]; fs=fa[o]; same=ks[1:]==ks[:-1]; f1=fs[:-1][same]; f2=fs[1:][same]
dots=(nf[f1]*nf[f2]).sum(1); print('adjacent normal dot<-0.9 (folds):',(dots<-0.9).sum(),' dot<0:',(dots<0).sum())
# self intersections per band (open3d brute force on small bands)
import open3d as o3d
def si(zlo,zhi,rmax=None):
    sel=(Q[:,:,2].min(1)>=zlo)&(Q[:,:,2].max(1)<zhi); Fb=F[sel]
    if len(Fb)>400000: return None,len(Fb)
    u=np.unique(Fb); rm=-np.ones(len(Y),np.int64); rm[u]=np.arange(len(u))
    m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y[u].astype(np.float64)),o3d.utility.Vector3iVector(rm[Fb]))
    return len(m.get_self_intersecting_triangles()),len(Fb)
for lo,hi in ((-0.2,-0.1),(-0.1,0.2),(0.2,0.5),(0.5,0.85),(0.85,1.0),(1.0,1.6),(1.6,2.4),(2.4,3.2),(3.2,3.9),(3.9,4.3),(4.3,4.6),(4.5,4.9),(4.9,5.3),(5.3,5.8),(5.8,6.2)):
    r=si(lo,hi); print('self-intersections z %.2f..%.2f: %s (tris %d)'%(lo,hi,r[0],r[1]),flush=True)
