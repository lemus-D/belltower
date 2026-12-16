import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
d=np.load('loc.npz'); Y=d['Y'];C=d['C'];F=d['F']
pk=np.rint(Y/1e-5).astype(np.int64); u,first,inv=np.unique(pk,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
P=Y[first]; G=inv[F]; nv=len(P)
np.savez('pw.npz',P=P,G=G,vmap=inv)
print('welded verts',nv)
deg=(G[:,0]==G[:,1])|(G[:,1]==G[:,2])|(G[:,0]==G[:,2]); print('collapsed faces at 1e-5 weld',deg.sum())
G=G[~deg]
e=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]); fo=np.tile(np.arange(len(G)),3)
es=np.sort(e,1); k=es[:,0]*nv+es[:,1]
uk,iv,cnt=np.unique(k,return_inverse=True,return_counts=True)
print('edges',len(uk),'boundary',(cnt==1).sum(),'nonmanifold',(cnt>2).sum(), 'nm count dist',np.bincount(cnt))
dk=e[:,0]*nv+e[:,1]; ud,dc=np.unique(dk,return_counts=True); print('directed edge dup',(dc>1).sum())
A=sp.coo_matrix((np.ones(len(G)),(G[:,0],G[:,1])),shape=(nv,nv))+sp.coo_matrix((np.ones(len(G)),(G[:,1],G[:,2]),),shape=(nv,nv))
nc,lab=connected_components(A,directed=False)
fc=np.bincount(lab[G[:,0]],minlength=nc); order=np.argsort(-fc)
print('components',(fc>0).sum())
for c in order[:30]:
    if fc[c]==0: break
    m=lab[G[:,0]]==c; pts=P[np.unique(G[m])]
    print(' comp faces',fc[c],'bbox',pts.min(0).round(3),pts.max(0).round(3), 'ext vol?')
# small components
small=[(c,fc[c]) for c in range(nc) if 0<fc[c]<500]
print('components <500 faces',len(small))
# boundary loops
bm=cnt[iv]==1; be=es[bm]; 
def loops(be):
    B=sp.coo_matrix((np.ones(len(be)),(be[:,0],be[:,1])),shape=(nv,nv)); n2,l2=connected_components(B,directed=False)
    bv=np.unique(be); L={}
    for v in bv: L.setdefault(l2[v],[]).append(v)
    return L
if len(be):
    L=loops(be); print('boundary loops (position-welded)',len(L), 'boundary edges',len(be))
    for l,vs in sorted(L.items(),key=lambda t:-len(t[1]))[:60]:
        p=P[vs]; print('  loop nv',len(vs),'centre',p.mean(0).round(3),'ext',(p.max(0)-p.min(0)).round(3))
# nonmanifold vertices (fan count>1)
