import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work"); sys.path.insert(0,"C:/Colmap/belltower_proj/recon")
import numpy as np
from qa_common import *
import tower_frame as tf
c1,u1,r1=tf.tower_frame()
P,C,T=read_ply('bell_tower_mesh_clean_v2.ply')
h=(P-c1)@u1
e1=np.cross(u1,[1,0,0]);e1/=np.linalg.norm(e1);e2=np.cross(u1,e1)
X=np.stack([(P-c1)@e1,(P-c1)@e2],1)
# rotation search for min-area rect on shaft slice
def rect(X):
    best=None
    for t in np.radians(np.arange(0,90,0.5)):
        R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]);Y=X@R
        w=np.percentile(Y[:,0],[0.5,99.5]);d=np.percentile(Y[:,1],[0.5,99.5]);a=(w[1]-w[0])*(d[1]-d[0])
        if best is None or a<best[0]: best=(a,t,w[1]-w[0],d[1]-d[0],((w[0]+w[1])/2,(d[0]+d[1])/2))
    return best
for lo,hi in [(1.2,1.5),(2.0,2.3),(3.0,3.3),(3.6,3.8),(4.1,4.4),(4.8,5.0),(0.1,0.4),(0.6,0.8)]:
    m=(h>lo)&(h<hi); b=rect(X[m]); print('h %.1f-%.1f  rect %.3f x %.3f  (rot %.1f deg) centre %s'%(lo,hi,b[2],b[3],np.degrees(b[1]),np.round(b[4],3)))
# loops
L=np.load('qa_boundary_loops.npy'); print('loops',len(L),'perim sum',L[:,0].sum().round(2),' <0.1:',(L[:,0]<0.1).sum(),' 0.1-0.3:',((L[:,0]>=0.1)&(L[:,0]<0.3)).sum(),' >=0.3:',(L[:,0]>=0.3).sum())
print('loops by h-band (count, perimeter):')
for lo,hi in [(-0.2,0.0),(0.0,0.6),(0.6,1.2),(1.2,3.8),(3.8,4.3),(4.3,4.8),(4.8,6.3)]:
    m=(L[:,2]>=lo)&(L[:,2]<hi); print('  %.1f..%.1f n=%d perim %.2f'%(lo,hi,m.sum(),L[m,0].sum()))
# clock/belfry: nothing. colour: count sky-coloured vertices by h
Cf=C.astype(int); sky=(Cf[:,2]>Cf[:,0]+25)&(Cf[:,2]>150)
for lo,hi in [(-0.2,0.5),(0.5,1.2),(1.2,3.8),(3.8,5.4),(5.4,6.3)]:
    m=(h>=lo)&(h<hi); print('sky-blue verts h %.1f-%.1f: %d / %d'%(lo,hi,(sky&m).sum(),m.sum()))
blk=Cf.max(1)<20
for lo,hi in [(-0.2,0.5),(0.5,1.2),(1.2,3.8),(3.8,5.4),(5.4,6.3)]:
    m=(h>=lo)&(h<hi); print('black verts h %.1f-%.1f: %d'%(lo,hi,(blk&m).sum()))
