import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
from load import read_ply,to_local
X,C,F=read_ply('bell_tower_mesh_clean_v5_fix1.ply'); Y=to_local(X)
e=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],1); k=e[:,0].astype(np.int64)*len(Y)+e[:,1]
u,c=np.unique(k,return_counts=True); print('edges',len(u),'bnd',(c==1).sum(),'nm',(c>2).sum())
b=u[c==1]; bv=np.unique(np.r_[b//len(Y),b%len(Y)]); P=Y[bv]; print(len(bv))
import collections
# cluster boundary verts coarse
q=np.round(P/0.05).astype(int); cl=collections.Counter(map(tuple,q)); 
for kk,v in cl.most_common(12): print(np.array(kk)*0.05,v)
a=np.linalg.norm(np.cross(Y[F[:,1]]-Y[F[:,0]],Y[F[:,2]]-Y[F[:,0]]),axis=1)/2; print('degen',(a<1e-9).sum())
print('z<0 span', Y[:,2].min())
