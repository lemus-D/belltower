import sys; sys.path.insert(0,'v3'); sys.path.insert(0,'.')
import numpy as np, scipy.sparse as sp
from common2 import *; from meshlib import *
R,ce2=frame()
X,C,F=read_mesh(W+'bell_tower_mesh_clean_v3.ply'); X=X.astype(np.float64); F=F.astype(np.int64)
Y=(X-ce2)@R.T; nv=len(Y)
print('verts',nv,'faces',len(F),'bbox min',Y.min(0).round(3),'max',Y.max(0).round(3))
print('face idx range',F.min(),F.max(),'unreferenced verts',nv-len(np.unique(F)))
n,lab=components(F,nv); cnt=np.bincount(lab); print('components',n,sorted(cnt)[::-1][:8])
for c in np.argsort(cnt)[::-1][1:6]:
    m=lab==c; print('  small comp',c,cnt[c],'verts, z',Y[m,2].min().round(3),Y[m,2].max().round(3),'xy',Y[m,:2].mean(0).round(3))
ui,uj,c=undirected(F,nv); print('edges',len(ui),'nonmanifold(>2)',(c>2).sum(),'boundary',(c==1).sum(), 'count dist',np.bincount(c))
nm=c>2
if nm.any():
    p=Y[ui[nm]]; print('  NM edge z range',p[:,2].min().round(3),p[:,2].max().round(3)); 
    h=np.histogram(p[:,2],bins=[-1,0,1,2,3,4,4.6,5,6,7])[0]; print('  NM by z bins',h)
# non-manifold vertices: boundary-fan check (vertex with >1 fan)
E=edges_of(F); fw=E[:,0]*nv+E[:,1]; _,cc=np.unique(fw,return_counts=True); print('orientation-conflict (dup directed) edges',(cc>1).sum())
# vertex fan count
fa=np.repeat(np.arange(len(F)),3); vv=F.ravel()
valence_faces=np.bincount(vv,minlength=nv)
# count of fans: connected comps of faces around vertex via shared edges -> approx using edge-manifold: a vertex is manifold if (#incident faces) == (#incident edges) for closed fan or edges = faces+1 for open fan
inc_edges=np.bincount(np.concatenate([ui,uj]),minlength=nv)
bnd_v=np.zeros(nv,int); bm=c==1; np.add.at(bnd_v,ui[bm],1); np.add.at(bnd_v,uj[bm],1)
nmv=((bnd_v==0)&(inc_edges!=valence_faces))|((bnd_v==2)&(inc_edges!=valence_faces+1))|(bnd_v>2)
print('non-manifold (pinch) vertices',nmv.sum(), 'with >2 boundary edges',(bnd_v>2).sum())
if nmv.any(): print('  pinch z hist',np.histogram(Y[nmv,2],bins=[-1,0,1,2,3,4,4.6,5,6,7])[0])
loops=boundary_loops(F,nv); print('boundary loops',len(loops),sorted([len(l) for l in loops])[::-1][:15])
for l in sorted(loops,key=len)[::-1][:15]:
    P=Y[l]; per=np.linalg.norm(P-np.roll(P,1,0),axis=1).sum(); print('  loop n=%d perim=%.3f centroid=%s z %.3f..%.3f'%(len(l),per,P.mean(0).round(3),P[:,2].min(),P[:,2].max()))
Q=Y[F]; cr=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]); ar=np.linalg.norm(cr,axis=1)/2
e=np.stack([np.linalg.norm(Q[:,i]-Q[:,(i+1)%3],axis=1) for i in range(3)],1)
print('area pct',np.percentile(ar,[0,1,50,99,100]),'zero-area(<1e-12)',(ar<1e-12).sum(),'<1e-9',(ar<1e-9).sum())
asp=e.max(1)**2/(ar*2*1.1547+1e-30); print('aspect>10',(asp>10).sum(),'>30',(asp>30).sum(),'>100',(asp>100).sum(),'>1000',(asp>1000).sum())
mn=e.min(1); print('min edge<1e-4:',(mn<1e-4).sum(),' edge pct 1/50/99/max',np.percentile(e,[1,50,99,100]).round(4))
bad=asp>30
if bad.any():
    cz=Q[bad].mean(1); print('  sliver z hist',np.histogram(cz[:,2],bins=[-1,0,1,2,3,4,4.6,5,6,7])[0])
# normals
nrm=cr/(np.linalg.norm(cr,axis=1,keepdims=True)+1e-30); cen=Q.mean(1)
rad=np.linalg.norm(cen[:,:2],axis=1)
for lo,hi in ((-1,0.2),(0.2,0.85),(0.85,1.0),(1,2),(2,3),(3,3.8),(3.8,4.6),(4.6,5.4),(5.4,7)):
    s=(cen[:,2]>=lo)&(cen[:,2]<hi)&(np.abs(nrm[:,2])<0.5)
    if s.sum(): print('  z %.2f..%.2f side faces %d outward-frac %.3f (radial)'%(lo,hi,s.sum(),np.mean((nrm[s,:2]*cen[s,:2]).sum(1)>0)))
# global signed volume
vol=np.einsum('ij,ij->i',Q[:,0],np.cross(Q[:,1],Q[:,2])).sum()/6; print('signed volume',vol,'(neg => inward)')
# adjacent fold
fa=np.tile(np.arange(len(F)),3); a=F.T.ravel() if False else np.concatenate([F[:,0],F[:,1],F[:,2]]); b=np.concatenate([F[:,1],F[:,2],F[:,0]])
key=np.minimum(a,b)*nv+np.maximum(a,b); o=np.argsort(key,kind='stable'); ks=key[o]; fs=fa[o]; sm=ks[1:]==ks[:-1]; f1=fs[:-1][sm]; f2=fs[1:][sm]
d=(nrm[f1]*nrm[f2]).sum(1); print('adjacent dot<0',(d<0).sum(),'dot<-0.5',(d<-0.5).sum(),'dot<-0.9',(d<-0.9).sum())
bf=d<-0.5
if bf.any(): print('  fold z hist',np.histogram(cen[f1[bf],2],bins=[-1,0,1,2,3,4,4.6,5,6,7])[0])
# colour
L_=C.astype(float); lum=L_.mean(1); print('colour mean',L_.mean(0).round(1),'std',L_.std(0).round(1),'lum pct',np.percentile(lum,[0.1,1,50,99,99.9]).round(1))
print('near-black(<20)',(lum<20).sum(),'near-white(>235)',(lum>235).sum(),'pure 0,0,0',(L_.sum(1)==0).sum(),'pure 255',(L_.min(1)==255).sum())
# colour neighbour jump
dc=np.abs(L_[a[:len(F)]]-L_[b[:len(F)]]).max(1)  # 1 edge per face
print('edge colour jump >120:',(dc>120).sum(),'of',len(dc))
# colour by height band
for lo,hi in ((-1,0.2),(0.2,0.85),(0.85,2),(2,3.8),(3.8,4.6),(4.6,7)):
    m=(Y[:,2]>=lo)&(Y[:,2]<hi); 
    if m.sum(): print('  col z %.2f..%.2f n=%d mean %s'%(lo,hi,m.sum(),L_[m].mean(0).round(0)))
np.savez('qa_v3_cache.npz',Y=Y.astype(np.float32),F=F.astype(np.int32),C=C)
