"""v5 loader: read v4 ply, transform to tower-local frame (z up, x/y along shaft faces)."""
import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v3'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work')
import numpy as np
from common2 import frame
W='C:/Colmap/belltower_proj/final/clean_mesh_work/'
def read_ply(p):
    d=open(p,'rb').read(); e=d.index(b'end_header')+11
    hdr=d[:e].decode(); nv=int(hdr.split('element vertex ')[1].split()[0]); nf=int(hdr.split('element face ')[1].split()[0])
    V=np.frombuffer(d,np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')]),count=nv,offset=e)
    X=np.c_[V['x'],V['y'],V['z']].astype(np.float64); C=np.c_[V['r'],V['g'],V['b']]
    Fd=np.frombuffer(d,np.dtype([('n','u1'),('i','<i4',3)]),count=nf,offset=e+nv*15)
    return X,C,Fd['i'].copy()
def to_local(X):
    R,ce2=frame(); return ((X-ce2)@R.T).astype(np.float32)
def load_v4():
    X,C,F=read_ply(W+'bell_tower_mesh_clean_v4.ply'); return to_local(X),C,F
