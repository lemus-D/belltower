import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work"); sys.path.insert(0,"C:/Colmap/belltower_proj/recon")
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from qa_common import *
import tower_frame as tf
c1,u1,r1=tf.tower_frame()
P,C,T=read_ply('bell_tower_mesh_clean_v2.ply')
a,b,c=P[T[:,0]],P[T[:,1]],P[T[:,2]]; S=np.concatenate([P,(a+b+c)/3]); del a,b,c
d=open('../../recon/dense/meshed-clean.ply','rb').read(); e=d.index(b'end_header')+11
V=np.frombuffer(d,np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')]),count=4125830,offset=e)
PM=np.stack([V['x'],V['y'],V['z']],1); del d
tS=cKDTree(S); tM=cKDTree(PM)
dd='C:/Colmap/belltower_proj/splat/results/tower3/views_train/'
c=np.load(dd+'cameras.npz'); N2C=c['norm_to_colmap']
pts=[]
for i in range(0,491,5):
    D=np.load(dd+'depth_%04d.npy'%i); A=np.array(Image.open(dd+'alpha_%04d.png'%i)); A=A[...,0] if A.ndim>2 else A
    K=c['K'][i];c2w=c['c2w'][i]; H,W=D.shape; v,u=np.mgrid[0:H:6,0:W:6]; z=D[v,u]; m=(z>0)&(A[v,u]>127)
    x=(u[m]-K[0,2])/K[0,0]*z[m]; y=(v[m]-K[1,2])/K[1,1]*z[m]
    p=(c2w[:3,:3]@np.stack([x,y,z[m]])).T+c2w[:3,3]
    pc=(N2C[:3,:3]@p.T).T+N2C[:3,3]
    h,r=tf.cyl(pc,c1,u1); k=(r<1.8)&(h>-0.3)&(h<7); pts.append(pc[k])
X=np.concatenate(pts); print('splat pts',len(X))
dS,_=tS.query(X,workers=4); dMm,_=tM.query(X,workers=4)
h,r=tf.cyl(X,c1,u1); TH=0.0536
print('overall median |splat-v2| %.4f  |splat-M| %.4f'%(np.median(dS),np.median(dMm)))
for lo in np.arange(-0.2,6.4,0.3):
    m=(h>=lo)&(h<lo+0.3)
    if m.sum()>200: print('h %.1f-%.1f n=%7d  v2: med %.4f p90 %.4f >TH %.3f | M: med %.4f p90 %.4f >TH %.3f'%(lo,lo+0.3,m.sum(),np.median(dS[m]),np.percentile(dS[m],90),(dS[m]>TH).mean(),np.median(dMm[m]),np.percentile(dMm[m],90),(dMm[m]>TH).mean()))
# spire top: splat points above h=5.4 -> highest points and v2's
print('splat top h pct',np.percentile(h[h>5],[50,99,99.9,100]).round(3)); hv,_=tf.cyl(S,c1,u1); hm,_=tf.cyl(PM,c1,u1)
print('v2 top',hv.max(),'M top',hm.max(),'M 99.99',np.percentile(hm,99.99))
# angular (4 faces) for far points in shaft h1.2-4.6
m=(h>1.2)&(h<4.6)&(dS>TH); print('shaft splat pts >TH from v2:',m.sum(),'of',((h>1.2)&(h<4.6)).sum())
np.savez('qa6_splat.npz',X=X[dS>TH].astype(np.float32),dS=dS[dS>TH],dM=dMm[dS>TH])
