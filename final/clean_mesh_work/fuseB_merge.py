import sys, numpy as np, open3d as o3d
sys.path.insert(0,'C:/Colmap/belltower_proj/recon')
from tower_frame import read_fused
c=np.load('C:/Colmap/belltower_proj/splat/results/tower3/views_train/cameras.npz'); M=c['norm_to_colmap']
s=np.cbrt(abs(np.linalg.det(M[:3,:3]))); T=float(c['h_hi']-c['h_lo'])*s; vox=T/1500
print('s',s,'Tcol',T,'vox',vox,flush=True)
Rm=M[:3,:3]/s  # rotation part
d=np.load('fuseB_splatpts.npz'); P=d['P'];N=d['N'];C=d['C']
def ds(Pc,Nc,Cc,vx):
    pc=o3d.geometry.PointCloud(); pc.points=o3d.utility.Vector3dVector(Pc.astype(np.float64))
    pc.normals=o3d.utility.Vector3dVector(Nc.astype(np.float64)); pc.colors=o3d.utility.Vector3dVector(Cc.astype(np.float64)/255)
    q=pc.voxel_down_sample(vx)
    return np.asarray(q.points).astype(np.float32),np.asarray(q.normals).astype(np.float32),(np.clip(np.asarray(q.colors),0,1)*255).astype(np.uint8)
outs=[]
CH=8_000_000
for a in range(0,len(P),CH):
    Pc=(M[:3,:3]@P[a:a+CH].T.astype(np.float64)).T+M[:3,3]; Nc=(Rm@N[a:a+CH].T.astype(np.float64)).T
    outs.append(ds(Pc,Nc,C[a:a+CH],vox)); print('chunk',a,len(outs[-1][0]),flush=True)
del P,N,C,d
sp=[np.concatenate([o[i] for o in outs]) for i in range(3)]; del outs
sp=ds(*sp,vox); print('splat ds',len(sp[0]),flush=True)
F=read_fused(__import__('pathlib').Path('C:/Colmap/belltower_proj/recon/dense/fused_clean.ply'))
print('mvs',len(F),flush=True)
outs=[]
for a in range(0,len(F),CH):
    f=F[a:a+CH]
    outs.append(ds(np.stack([f['x'],f['y'],f['z']],1),np.stack([f['nx'],f['ny'],f['nz']],1),np.stack([f['r'],f['g'],f['b']],1),vox)); print('mvs chunk',a,len(outs[-1][0]),flush=True)
mv=[np.concatenate([o[i] for o in outs]) for i in range(3)]; del outs,F
mv=ds(*mv,vox); print('mvs ds',len(mv[0]),flush=True)
np.savez('fuseB_sp_mv.npz',sp0=sp[0],sp1=sp[1],sp2=sp[2],mv0=mv[0],mv1=mv[1],mv2=mv[2])
U=[np.concatenate([sp[i],mv[i]]) for i in range(3)]
U=list(ds(*U,vox*1.5)); print('union',len(U[0]),flush=True)
nrm=np.linalg.norm(U[1],axis=1); U[1]/=np.maximum(nrm,1e-9)[:,None]
np.savez('fuseB_union.npz',P=U[0],N=U[1],C=U[2],nsplat=len(sp[0]),nmvs=len(mv[0]))
