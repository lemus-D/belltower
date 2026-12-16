import sys,numpy as np
from scipy.spatial import cKDTree
vt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])
def rd(p):
    d=open(p,'rb').read(2000);e=d.index(b'end_header')+11
    nv=int([l for l in d[:e].decode().splitlines() if l.startswith('element vertex')][0].split()[2])
    V=np.fromfile(p,vt,count=nv,offset=e);return np.stack([V['x'],V['y'],V['z']],1).astype(np.float64)
c=np.load('C:/Colmap/belltower_proj/splat/results/tower3/views_train/cameras.npz')
M=c['norm_to_colmap'];s=np.cbrt(abs(np.linalg.det(M[:3,:3])));up=c['up'];centre=c['centre'];hlo=float(c['h_lo']);T=float(c['h_hi']-c['h_lo'])
A=rd(sys.argv[1]);B=rd(sys.argv[2])
Mi=np.linalg.inv(M);tf=lambda X:(Mi[:3,:3]@X.T).T+Mi[:3,3]
A=tf(A);B=tf(B)
B=B[np.random.default_rng(0).choice(len(B),min(len(B),600000),replace=False)]
# restrict B to shaft+arcade region comparable
dA=cKDTree(B).query(A)[0]/s;dB=cKDTree(A).query(B)[0]
Q=B-centre;h=(Q@up-hlo)/T
print('scale s',s)
print('TSDF->MVS mean %.4f p95 %.4f (splat units)  = %.4f / %.4f of T'%(dA.mean(),np.percentile(dA,95),dA.mean()/T,np.percentile(dA,95)/T))
print('MVS->TSDF mean %.4f p95 %.4f'%(dB.mean(),np.percentile(dB,95)))
for a in np.arange(0,1.0,0.1):
    m=(h>=a)&(h<a+0.1)
    if m.sum(): print(f'h {a:.1f}: coverage(<0.01) {np.mean(dB[m]<0.01):.2f}  median {np.median(dB[m]):.4f}')
