import sys
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work')
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v3'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2')
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s3'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np
from tjunction import tjunction_repair
def weld(V,C,F,GRID=1e-6):
    V=np.round(V/GRID)*GRID
    key=np.concatenate([np.rint(V/GRID).astype(np.int64),C.astype(np.int64)],1)
    uk,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
    Vn=V[first]; Cn=C[first].astype(np.uint8); Fn=inv[F]
    deg=(Fn[:,0]==Fn[:,1])|(Fn[:,1]==Fn[:,2])|(Fn[:,0]==Fn[:,2]); Fn=Fn[~deg]
    fs=np.sort(Fn,1); _,ui=np.unique(fs,axis=0,return_index=True)
    if len(ui)<len(Fn): keep=np.zeros(len(Fn),bool); keep[ui]=True; Fn=Fn[keep]
    return Vn,Cn,Fn
def cleanup(Vn,Fn,passes=6):
    pk=np.rint(Vn/1e-6).astype(np.int64); _,pid=np.unique(pk,axis=0,return_inverse=True); pid=pid.ravel()
    for it in range(passes):
        Fp=pid[Fn]
        a=Vn[Fn]; area=0.5*np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)
        e=np.concatenate([Fp[:,[0,1]],Fp[:,[1,2]],Fp[:,[2,0]]]); fo=np.tile(np.arange(len(Fn)),3)
        es=np.sort(e,1); k=es[:,0]*(pid.max()+1)+es[:,1]
        uk,inv,cnt=np.unique(k,return_inverse=True,return_counts=True); inv=inv.ravel()
        bad=np.nonzero(cnt>2)[0]
        if len(bad)==0: break
        order=np.argsort(inv,kind='stable'); inv_s=inv[order]; fo_s=fo[order]
        start=np.searchsorted(inv_s,bad); end=np.searchsorted(inv_s,bad,side='right')
        kill=np.zeros(len(Fn),bool)
        for s_,e_ in zip(start,end):
            fs_=fo_s[s_:e_]; ar_=area[fs_]; o=np.argsort(ar_)
            for q in o[:len(fs_)-2]: kill[fs_[q]]=True
        Fn=Fn[~kill]; print('  cleanup pass',it,'non-manifold edges',len(bad),'faces dropped',kill.sum())
    return Fn
def compact(Vn,Cn,Fn):
    u=np.unique(Fn); rm=-np.ones(len(Vn),np.int64); rm[u]=np.arange(len(u)); return Vn[u],Cn[u],rm[Fn]
def write_ply(path,Vw,Cn,Fn):
    nv,nf=len(Vw),len(Fn)
    hdr=('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
         'property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n'%(nv,nf))
    vr=np.zeros(nv,np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')]))
    Xw=Vw.astype(np.float32); vr['x'],vr['y'],vr['z']=Xw[:,0],Xw[:,1],Xw[:,2]; vr['r'],vr['g'],vr['b']=Cn[:,0],Cn[:,1],Cn[:,2]
    fr=np.zeros(nf,np.dtype([('n','u1'),('i','<i4',3)])); fr['n']=3; fr['i']=Fn.astype(np.int32)
    with open(path,'wb') as f: f.write(hdr.encode()); f.write(vr.tobytes()); f.write(fr.tobytes())
def signed_volume(V,F):
    a=V[F[:,0]];b=V[F[:,1]];c=V[F[:,2]]; return float(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6)
