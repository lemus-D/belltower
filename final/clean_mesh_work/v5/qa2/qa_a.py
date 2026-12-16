import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, load, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
X,C,F=load.read_ply('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/bell_tower_mesh_clean_v5_fix1.ply')
Y=load.to_local(X).astype(np.float64); F=F.astype(np.int64)
print('V',len(Y),'F',len(F)); print('bbox',Y.min(0).round(3),Y.max(0).round(3))
np.savez('loc.npz',Y=Y,C=C,F=F)
nv=len(Y)
# unreferenced
ref=np.zeros(nv,bool); ref[F.ravel()]=True; print('unreferenced verts',(~ref).sum())
# degenerate
a=Y[F]; cr=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]); area=0.5*np.linalg.norm(cr,axis=1)
print('zero-idx-degenerate',((F[:,0]==F[:,1])|(F[:,1]==F[:,2])|(F[:,0]==F[:,2])).sum())
print('area min/med/max',area.min(),np.median(area),area.max(),' <1e-10:',(area<1e-10).sum(),' <1e-8:',(area<1e-8).sum(),' <1e-6:',(area<1e-6).sum())
el=np.stack([np.linalg.norm(a[:,1]-a[:,0],axis=1),np.linalg.norm(a[:,2]-a[:,1],axis=1),np.linalg.norm(a[:,0]-a[:,2],axis=1)],1)
q=4*np.sqrt(3)*area/(el**2).sum(1)
print('quality<0.01:',(q<0.01).sum(),' <0.001:',(q<0.001).sum(),' <1e-4:',(q<1e-4).sum())
# edges
e=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); fo=np.tile(np.arange(len(F)),3)
es=np.sort(e,1); k=es[:,0]*nv+es[:,1]
uk,inv,cnt=np.unique(k,return_inverse=True,return_counts=True)
print('edges',len(uk),'boundary',(cnt==1).sum(),'nonmanifold(>2)',(cnt>2).sum())
# directed duplicates (orientation inconsistent)
dk=e[:,0]*nv+e[:,1]; ud,dc=np.unique(dk,return_counts=True); print('directed edges used >1 (orientation conflict/nm):',(dc>1).sum())
# components
A=sp.coo_matrix((np.ones(len(F)),(F[:,0],F[:,1])),shape=(nv,nv)); A=A+sp.coo_matrix((np.ones(len(F)),(F[:,1],F[:,2])),shape=(nv,nv))
nc,lab=connected_components(A,directed=False)
vc=np.bincount(lab[F[:,0]],minlength=nc); 
fc=np.bincount(lab[F[:,0]],minlength=nc)
order=np.argsort(-fc); print('components (referenced)',(fc>0).sum())
for c in order[:15]:
    if fc[c]==0: continue
    m=lab[F[:,0]]==c; pts=Y[np.unique(F[m])]
    print(' comp',c,'faces',fc[c],'bbox',pts.min(0).round(2),pts.max(0).round(2))
np.save('comp_lab.npy',lab)
# position duplicates
pk=np.rint(Y/1e-5).astype(np.int64); u,idx,cn=np.unique(pk,axis=0,return_inverse=True,return_counts=True)
print('verts sharing position (1e-5) with another:', (cn[idx]>1).sum(), ' unique pos',len(u))
# boundary loops
bm=cnt[inv]==1; be=es[bm]
print('boundary edges',len(be))
if len(be):
    B=sp.coo_matrix((np.ones(len(be)),(be[:,0],be[:,1])),shape=(nv,nv)); n2,l2=connected_components(B,directed=False)
    bv=np.unique(be); 
    loops={}
    for v in bv: loops.setdefault(l2[v],[]).append(v)
    print('boundary loops',len(loops))
    for l,vs in sorted(loops.items(),key=lambda t:-len(t[1]))[:40]:
        p=Y[vs]; print('  loop nverts',len(vs),'centre',p.mean(0).round(3),'extent',(p.max(0)-p.min(0)).round(3))
