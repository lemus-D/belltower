import numpy as np, sys
sys.path.insert(0,'C:/Colmap/belltower_proj/recon')
def read_ply(p):
    d=open(p,'rb').read(); e=d.index(b'end_header')+11
    hdr=d[:e].decode(); nv=int(hdr.split('element vertex ')[1].split()[0]); nf=int(hdr.split('element face ')[1].split()[0])
    V=np.frombuffer(d,np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')]),count=nv,offset=e)
    o=e+nv*15
    F=np.frombuffer(d,np.dtype([('n','u1'),('a','<i4'),('b','<i4'),('c','<i4')]),count=nf,offset=o)
    assert (F['n']==3).all()
    P=np.stack([V['x'],V['y'],V['z']],1).astype(np.float64); C=np.stack([V['r'],V['g'],V['b']],1)
    T=np.stack([F['a'],F['b'],F['c']],1).astype(np.int64)
    return P,C,T
def frame():
    c=np.load('C:/Colmap/belltower_proj/splat/results/tower3/views_train/cameras.npz')
    M=c['norm_to_colmap']; s=np.linalg.norm(M[:3,0]); R=M[:3,:3]/s
    up=R@c['up']; up/=np.linalg.norm(up); cen=M[:3,:3]@c['centre']+M[:3,3]
    return cen,up,s,float(c['h_lo']),float(c['h_hi'])
