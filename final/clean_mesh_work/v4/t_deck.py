import sys; sys.path.insert(0,'.')
import numpy as np, triangle as tr
from meshlib import *
d=np.load('../v2/cache/s1.npz'); Y,C,F=d['Y'].copy(),d['C'],d['F']
loops=boundary_loops(F,len(Y))
cand=[l for l in loops if 0.88<Y[l][:,2].mean()<1.0 and len(l)>500]
cand.sort(key=lambda l:np.hypot(*Y[l][:,:2].T).mean())
for l in cand:
    s=split_pinches(l); print(len(l),[len(x) for x in s])
S_=max(split_pinches(cand[0]),key=len); A_=max(split_pinches(cand[1]),key=len)
for nm,l in (('shaft',S_),('rim',A_)):
    P=Y[l]; print(nm,len(l),'z',P[:,2].min(),P[:,2].max(),'cheb',np.maximum(abs(P[:,0]),abs(P[:,1])).min(),np.maximum(abs(P[:,0]),abs(P[:,1])).max(),'perim',np.linalg.norm(P-np.roll(P,1,0),axis=1).sum())
    e=np.linalg.norm(P-np.roll(P,1,0),axis=1); print(' edge len pct',np.percentile(e,[50,90,99,100]))
from shapely.geometry import Polygon, Point
pa=Polygon(Y[A_][:,:2]); ps=Polygon(Y[S_][:,:2]); print('valid',pa.is_valid,ps.is_valid,pa.area,ps.area)
nA,nS=len(A_),len(S_)
V=np.concatenate([Y[A_][:,:2],Y[S_][:,:2]]).astype(np.float64)
seg=np.array([[i,(i+1)%nA] for i in range(nA)]+[[nA+i,nA+(i+1)%nS] for i in range(nS)])
hole=np.array(ps.representative_point().coords)
r=tr.triangulate(dict(vertices=V,segments=seg,holes=hole),'pa0.00012')
print(r['vertices'].shape,r['triangles'].shape, np.abs(r['vertices'][:len(V)]-V).max())
extra=r['vertices'][len(V):]
# are extra on boundary?
from shapely.geometry import LineString, MultiPoint
bd=pa.exterior.union(ps.exterior)
dd=np.array([bd.distance(Point(p)) for p in extra]); print('extra',len(extra),'on boundary',(dd<1e-6).sum())
