import sys, json, numpy as np, time
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work')
from cmp_common import *
W='C:/Colmap/belltower_proj/final/clean_mesh_work/'
def frame():
    ce,up,rad=tower_frame()
    J=json.load(open(W+'cmp_out/theta.json')); th=J['t0']; ce2=np.array(J['ce2'])
    a=np.cross(up,[1.0,0,0]); a/=np.linalg.norm(a)
    b=np.cross(up,a)
    ex=np.cos(th)*a+np.sin(th)*b; ey=np.cross(up,ex)
    R=np.stack([ex,ey,up]); return R,ce2
def write_ply(p,X,C,F):
    X=np.ascontiguousarray(X,np.float32); n=len(X)
    V=np.empty(n,VT); V['x']=X[:,0];V['y']=X[:,1];V['z']=X[:,2]
    V['r']=C[:,0];V['g']=C[:,1];V['b']=C[:,2]
    Fd=np.empty(len(F),np.dtype([("n","u1"),("i","<i4",3)])); Fd['n']=3; Fd['i']=F
    hdr=("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
         "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n")%(n,len(F))
    with open(p,'wb') as f:
        f.write(hdr.encode()); f.write(V.tobytes()); f.write(Fd.tobytes())
