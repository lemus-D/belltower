import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
from asm_lib import *
from common2 import frame
d=np.load('final_local2.npz'); V=d['V'];C=d['C'].astype(float);F=d['F']
pk=np.rint(V/1e-6).astype(np.int64); _,first,inv=np.unique(pk,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
n=inv.max()+1; cs=np.zeros((n,3)); np.add.at(cs,inv,C); cn=np.bincount(inv,minlength=n)[:,None]
Cn=np.rint(cs/cn).astype(np.uint8); Vn=V[first]; Fn=inv[F]
deg=(Fn[:,0]==Fn[:,1])|(Fn[:,1]==Fn[:,2])|(Fn[:,0]==Fn[:,2]); Fn=Fn[~deg]
Vn,Cn,Fn=compact(Vn,Cn,Fn); R,ce2=frame()
write_ply('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/bell_tower_mesh_clean_v5_fix2_posweld.ply',Vn@R+ce2,Cn,Fn); print(len(Vn),len(Fn),signed_volume(Vn,Fn))
