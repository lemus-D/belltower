import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5")
import numpy as np, load
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
X,C,F=load.read_ply('../v5_step3.ply'); Y=load.to_local(X).astype(np.float64); F=F.astype(np.int64)
key=np.rint(Y*1e5).astype(np.int64); u,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
Fw=inv[F]; Yw=u/1e5
deg=(Fw[:,0]==Fw[:,1])|(Fw[:,1]==Fw[:,2])|(Fw[:,0]==Fw[:,2]); print('deg',deg.sum()); Fw=Fw[~deg]
e=np.sort(np.concatenate([Fw[:,[0,1]],Fw[:,[1,2]],Fw[:,[2,0]]]),1); fi=np.tile(np.arange(len(Fw)),3)
ue,ei,cnt=np.unique(e,axis=0,return_inverse=True,return_counts=True); ei=ei.ravel()
print('V',len(Yw),'F',len(Fw),'boundary',(cnt==1).sum(),'nm',(cnt>2).sum(), 'cnt hist',np.bincount(cnt))
# components
A=coo_matrix((np.ones(len(Fw)),(Fw[:,0],Fw[:,1])),shape=(len(Yw),)*2); 
n,lab=connected_components(coo_matrix((np.ones(len(Fw)*2),(np.r_[Fw[:,0],Fw[:,1]],np.r_[Fw[:,1],Fw[:,2]])),shape=(len(Yw),)*2),directed=False)
fl=lab[Fw[:,0]]; cs=np.bincount(fl); print('components',len(cs),'top',np.sort(cs)[::-1][:12])
# bad edges info
bad=np.nonzero(cnt>2)[0]; print('nm edges',len(bad))
m=np.isin(ei,bad); ff=fi[m]; print('faces on nm edges',len(np.unique(ff)))
pts=Yw[ue[bad]].mean(1); print(pts.min(0),pts.max(0))
# which comps are those faces
print(np.unique(fl[np.unique(ff)],return_counts=True))
np.savez('d4.npz',Yw=Yw,Fw=Fw,lab=fl)
