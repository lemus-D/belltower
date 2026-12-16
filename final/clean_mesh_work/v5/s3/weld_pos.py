"""Optional index-watertight variant: merge vertices that share a position (colour = mean), write v5/bell_tower_mesh_clean_v5_posweld.ply."""
import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v3'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
from common2 import frame
d=np.load('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/v5_step3_local.npz'); V=d['V']; C=d['C'].astype(np.float64); F=d['F']
pk=np.rint(V*1e6).astype(np.int64); uk,first,inv=np.unique(pk,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
Vn=V[first]; Cs=np.zeros((len(uk),3)); np.add.at(Cs,inv,C); Cn=np.rint(Cs/np.bincount(inv)[:,None]).astype(np.uint8)
Fn=inv[F]; deg=(Fn[:,0]==Fn[:,1])|(Fn[:,1]==Fn[:,2])|(Fn[:,0]==Fn[:,2]); Fn=Fn[~deg]
R,ce2=frame(); Xw=(Vn@R+ce2).astype(np.float32); nv,nf=len(Xw),len(Fn)
hdr=('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n'%(nv,nf))
vr=np.zeros(nv,np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])); vr['x'],vr['y'],vr['z']=Xw.T; vr['r'],vr['g'],vr['b']=Cn.T
fr=np.zeros(nf,np.dtype([('n','u1'),('i','<i4',3)])); fr['n']=3; fr['i']=Fn
open('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/bell_tower_mesh_clean_v5_posweld.ply','wb').write(hdr.encode()+vr.tobytes()+fr.tobytes())
# index-space report
e=np.sort(np.concatenate([Fn[:,[0,1]],Fn[:,[1,2]],Fn[:,[2,0]]]),1); ue,cnt=np.unique(e,axis=0,return_counts=True)
print('posweld verts',nv,'tris',nf,'boundary',(cnt==1).sum(),'nonmanifold',(cnt>2).sum())
