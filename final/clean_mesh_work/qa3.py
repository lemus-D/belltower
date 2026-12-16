import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work")
import numpy as np
from PIL import Image
d='C:/Colmap/belltower_proj/splat/results/tower3/views_train/'
c=np.load(d+'cameras.npz'); ce=c['centre'];up=c['up']
allh=[];allr=[]
for i in range(0,491,7):
    try: D=np.load(d+'depth_%04d.npy'%i)
    except Exception as e: continue
    A=np.array(Image.open(d+'alpha_%04d.png'%i)); 
    if A.ndim>2:A=A[...,0]
    K=c['K'][i];c2w=c['c2w'][i]
    H,W=D.shape; v,u=np.mgrid[0:H:4,0:W:4]; z=D[v,u]; m=(z>0)&(A[v,u]>127)
    x=(u[m]-K[0,2])/K[0,0]*z[m]; y=(v[m]-K[1,2])/K[1,1]*z[m]
    p=(c2w[:3,:3]@np.stack([x,y,z[m]]) ).T+c2w[:3,3]
    q=p-ce; h=q@up; r=np.linalg.norm(q-np.outer(h,up),axis=1)
    k=r<0.6; allh.append(h[k]); allr.append(r[k])
h=np.concatenate(allh); r=np.concatenate(allr)
print(len(h),'splat h pct',np.percentile(h,[0.01,0.1,1,50,99,99.9,99.99,100]).round(3))
for lo in np.arange(1.2,1.7,0.04):
    m=(h>=lo)&(h<lo+0.04); print('h %.2f n=%6d r med %.3f'%(lo,m.sum(),np.median(r[m]) if m.sum() else 0))
