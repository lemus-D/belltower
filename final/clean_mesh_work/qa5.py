import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work"); sys.path.insert(0,"C:/Colmap/belltower_proj/recon")
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from qa_common import *
import tower_frame as tf
c1,u1,r1=tf.tower_frame()
P,C,T=read_ply('bell_tower_mesh_clean_v2.ply')
d=open('../../recon/dense/meshed-clean.ply','rb').read(); e=d.index(b'end_header')+11
V=np.frombuffer(d,np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')]),count=4125830,offset=e)
PM=np.stack([V['x'],V['y'],V['z']],1); del d
# surface samples of v2: vertices + face centroids
a,b,c=P[T[:,0]],P[T[:,1]],P[T[:,2]]; S=np.concatenate([P,(a+b+c)/3]); del a,b,c
tM=cKDTree(PM); dv,_=tM.query(S,workers=4)
tS=cKDTree(S); dm,_=tS.query(PM,workers=4)
TH=0.01*5.356; print('threshold 1%% of splat height 5.356 = %.4f ; of mesh H 6.386 = %.4f'%(TH,0.01*6.386))
for nm,x in (('v2->M',dv),('M->v2',dm)):
    print(nm,'pct50/90/99/99.9/max',np.percentile(x,[50,90,99,99.9,100]).round(4),'frac>TH',(x>TH).mean().round(4))
def clusters(X,dist,label):
    m=dist>TH; Xs=X[m]; h,r=tf.cyl(Xs,c1,u1)
    # grid-cluster: 0.05 cells
    g=np.floor((Xs-c1)/0.1).astype(int); _,inv=np.unique(g,axis=0,return_inverse=True); inv=inv.ravel()
    ncell=inv.max()+1; cnt=np.bincount(inv); 
    # connect adjacent cells
    keys={tuple(k):i for i,k in enumerate(np.unique(g,axis=0))}
    ks=list(keys.keys()); rows=[];cols=[]
    for k,i in keys.items():
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    j=keys.get((k[0]+dx,k[1]+dy,k[2]+dz))
                    if j is not None: rows.append(i);cols.append(j)
    _,cl=connected_components(coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(ncell,)*2),directed=False)
    lab=cl[inv]; sizes=np.bincount(lab); o=np.argsort(-sizes)
    print(label,'disagree pts',m.sum(),'clusters',len(sizes))
    for k in o[:14]:
        q=lab==k; hh=h[q]; ang=np.degrees(np.arctan2(*(((Xs[q]-c1)-np.outer(hh,u1))@np.array([[1,0,0],[0,1,0],[0,0,1]])[:, :2].T[::-1]).mean(0)[:2])) if False else 0
        print('  n=%7d h %.2f..%.2f (%.0f%%..%.0f%% of 6.39) ctr %s maxd %.3f meand %.3f'%(sizes[k],hh.min(),hh.max(),100*(hh.min()+0.16)/6.39,100*(hh.max()+0.16)/6.39,Xs[q].mean(0).round(2),dist[m][q].max(),dist[m][q].mean()))
clusters(S,dv,'v2 points far from M')
clusters(PM,dm,'M points far from v2')
# by height band
h,_=tf.cyl(S,c1,u1)
for lo in np.arange(-0.2,6.3,0.4):
    m=(h>=lo)&(h<lo+0.4)
    if m.sum(): print('band h %.1f-%.1f v2 pts %6d  d50 %.4f d95 %.4f  frac>TH %.3f'%(lo,lo+0.4,m.sum(),np.median(dv[m]),np.percentile(dv[m],95),(dv[m]>TH).mean()))
np.savez('qa5_dev.npz',S=S[dv>TH].astype(np.float32),dv=dv[dv>TH],PM=PM[dm>TH].astype(np.float32),dm=dm[dm>TH])
