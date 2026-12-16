import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
from load import read_ply
X,C,F=read_ply('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/part_clocks_local.ply')
nf=len(F)//4; F=F[:nf]
# weld by position only for topology check
u,inv=np.unique(np.round(X/2e-6).astype(np.int64),axis=0,return_inverse=True)
G=inv[F]
e=np.sort(np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]),1)
uu,cnt=np.unique(e,axis=0,return_counts=True)
print('tris',nf,'edges',len(uu),'boundary',(cnt==1).sum(),'nonmanifold(>2)',(cnt>2).sum())
A=X[F]; ar=np.linalg.norm(np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]),axis=1)/2
print('area min/median',ar.min(),np.median(ar),'degenerate',(ar<1e-12).sum())
import os; print(os.path.getsize('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/part_clocks.ply')/1e6,'MB')
