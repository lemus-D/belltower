import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, os
from asm_lib import *
from topo import analyse
import load
from common2 import frame
X,Cc,F=load.read_ply('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/bell_tower_mesh_clean_v5_fix2.ply')
print('ply verts',len(X),'faces',len(F),'unused verts',len(X)-len(np.unique(F)),'size MB',os.path.getsize('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/bell_tower_mesh_clean_v5_fix2.ply')/1e6)
Y=load.to_local(X).astype(float)
print('signed volume (local)',signed_volume(Y,F),' world',signed_volume(X.astype(float),F))
o=analyse(Y,F)
print({k:v for k,v in o.items() if k!='loops'})
a=Y[F]; e1=a[:,1]-a[:,0]; e2=a[:,2]-a[:,0]; e3=a[:,2]-a[:,1]
ar=0.5*np.linalg.norm(np.cross(e1,e2),axis=1); L=np.stack([np.linalg.norm(e1,axis=1),np.linalg.norm(e2,axis=1),np.linalg.norm(e3,axis=1)],1)
q=4*np.sqrt(3)*ar/(L**2).sum(1)
print('faces q<1e-3',(q<1e-3).sum(),' q<1e-4',(q<1e-4).sum(),' area<1e-10',(ar<1e-10).sum(),' median area',np.median(ar))
# unique positions
pk=np.rint(Y/1e-6).astype(np.int64); u=np.unique(pk,axis=0); print('unique positions',len(u))
# faces per layout check
print('bbox',X.min(0),X.max(0))
