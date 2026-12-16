import sys, json, numpy as np, time
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work')
from cmp_common import *
ce,up,rad=tower_frame(); print('centre',ce,'up',up,'rad',rad)
J=json.load(open('C:/Colmap/belltower_proj/final/clean_mesh_work/cmp_out/theta.json')); print(J)
t0=time.time()
X,C,F=read_mesh('C:/Colmap/belltower_proj/recon/dense/meshed-clean.ply'); print(X.shape,F.shape,time.time()-t0)
print(X.min(0),X.max(0))
ce2=np.array(J['ce2'],np.float32); th=J['t0']
a=np.cross(up,[1.0,0,0]); a/=np.linalg.norm(a); b=np.cross(up,a)
ex=np.cos(th)*a+np.sin(th)*b; ey=np.cross(up,ex)
R=np.stack([ex,ey,up]).astype(np.float64)   # rows
print('R',R, 'det',np.linalg.det(R))
Y=((X-ce2)@R.T).astype(np.float32)
print('Y range',Y.min(0),Y.max(0))
h=Y[:,2]; r=np.hypot(Y[:,0],Y[:,1])
for h0 in np.arange(-0.3,6.4,0.1):
    m=(h>=h0)&(h<h0+0.1)
    if m.sum()==0: continue
    # extents along x,y
    print(f'h {h0:5.2f} n {m.sum():8d} x[{np.percentile(Y[m,0],1):6.3f},{np.percentile(Y[m,0],99):6.3f}] y[{np.percentile(Y[m,1],1):6.3f},{np.percentile(Y[m,1],99):6.3f}] rmax99 {np.percentile(r[m],99):.3f}')
