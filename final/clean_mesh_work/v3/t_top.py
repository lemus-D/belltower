import sys; sys.path.insert(0,'.')
import numpy as np
from top import build_top
from rend import sheet
Z0=4.545
# synthetic square loop CCW (matches M's loop edge direction: unknown) -> test
n=60; t=np.linspace(0,1,n,endpoint=False); s=0.335
pts=[]
for a,b_ in (((s,-s),(s,s)),((s,s),(-s,s)),((-s,s),(-s,-s)),((-s,-s),(s,-s))):
    for u in t: pts.append((a[0]+(b_[0]-a[0])*u,a[1]+(b_[1]-a[1])*u,Z0))
loop=np.array(pts,np.float32)[::-1].copy(); lc=np.tile(np.array([170,160,145],np.uint8),(len(loop),1))
V,C,T=build_top(loop,lc,Z0,(176,168,154))
print(V.shape,T.shape)
import trimesh
m=trimesh.Trimesh(V,T,process=False)
edges=m.edges_sorted; import numpy as np
u,c=np.unique(edges,axis=0,return_counts=True); print('edges',len(u),'bd',(c==1).sum(),'nm',(c>2).sum())
print('winding consistent',m.is_winding_consistent)

# add a fake belfry block beneath to look at it
sheet(V,C,T,[0,45],4.5,5.95,0.4,700,'look_top_test.png')
ed=m.edges_sorted; u,inv,c=np.unique(ed,axis=0,return_inverse=True,return_counts=True)
bd=u[c==1]; P=(V[bd[:,0]]+V[bd[:,1]])/2
import collections
print(np.histogram(P[:,2],bins=[4.5,4.546,4.68,4.7,5.0,5.04,5.14,5.2,5.3,5.8,6])[0])
r=np.hypot(P[:,0],P[:,1]); 
for z0,z1 in ((4.68,4.7),(5.04,5.14)):
    sel=(P[:,2]>z0)&(P[:,2]<z1); print(z0,z1,sel.sum(),np.round(np.unique(np.round(r[sel],3)),3)[:20])
sel=(abs(P[:,2]-4.545)<0.001); Q=P[sel]; print('cap bd',len(Q)); print(np.round(np.hypot(Q[:,0],Q[:,1]),3)[:10], 'max cheb',np.abs(Q[:,:2]).max(1).max(), 'min',np.abs(Q[:,:2]).max(1).min())
sel=(P[:,2]>4.546)&(P[:,2]<4.68); Q=P[sel]; print('mid',len(Q),np.round(Q[:6],3), np.unique(np.round(Q[:,2],3)))
