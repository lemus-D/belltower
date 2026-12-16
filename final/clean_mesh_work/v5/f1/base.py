"""f1/base.py: v5_step3 -> local-frame mesh with the old clock decal components removed (the main wall body is closed without them).
Output base.npz: V (n,3) float64 local, C (n,3) uint8, F (m,3) int64 (colour-split vertices as in the PLY)."""
import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5")
import numpy as np, load
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
X,C,F=load.read_ply('../v5_step3.ply'); Y=load.to_local(X).astype(np.float64); F=F.astype(np.int64)
key=np.rint(Y*1e5).astype(np.int64); u,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
Fw=inv[F]
r=np.r_[Fw[:,0],Fw[:,1],Fw[:,2]]; c=np.r_[Fw[:,1],Fw[:,2],Fw[:,0]]
n,lab=connected_components(coo_matrix((np.ones(len(r)),(r,c)),shape=(len(u),)*2),directed=False)
fl=lab[Fw[:,0]]; cs=np.bincount(fl); main=np.argmax(cs)
keep=(fl==main)
print('faces',len(F),'main',keep.sum(),'dropped',(~keep).sum())
Fk=F[keep]; used=np.unique(Fk); remap=-np.ones(len(Y),np.int64); remap[used]=np.arange(len(used))
np.savez('base.npz',V=Y[used],C=C[used],F=remap[Fk])
# clock frames from the dropped comps
big=np.nonzero(np.bincount(fl)==27456)[0]
for l in big:
    m=fl==l; v=Y[np.unique(F[m])]; print(l,np.round(v.min(0),4),np.round(v.max(0),4))
