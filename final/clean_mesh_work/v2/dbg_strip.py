import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
d=np.load('cache/s1.npz'); Y,F=d['Y'],d['F']
loops=boundary_loops(F,len(Y))
gl=[l for l in loops if len(l)>3000][0]
# half-edges of loop in traversal: gl[k]->gl[k+1]
he=set(zip(gl,gl[1:]+gl[:1]))
Yx=np.concatenate([Y,np.zeros((700,3),np.float32)]); nv=len(Y)
P=Y[gl]; ang=np.linspace(-np.pi,np.pi,700,endpoint=False)
r=np.hypot(P[:,0],P[:,1]); o=np.argsort(np.arctan2(P[:,1],P[:,0]))
rint=np.interp(ang,np.arctan2(P[:,1],P[:,0])[o],r[o],period=2*np.pi)
for k,(rr,a) in enumerate(zip(rint,ang)): Yx[nv+k]=(0.55*rr*np.cos(a),0.55*rr*np.sin(a),-0.17)
rids=list(range(nv,nv+700))
tris=bridge(Yx,gl,rids)
print('tris',len(tris))
used=0;rev=0
for t in tris:
    for e in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])):
        if e in he: used+=1
        if (e[1],e[0]) in he: rev+=1
print('same dir as M',used,'reverse of M',rev,'of',len(gl))
# ring edges: strip orientation of ring edges
rs=set(); 
for t in tris:
    for e in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])):
        if e[0]>=nv and e[1]>=nv: rs.add(e)
print('ring edges',len(rs),'sample',list(rs)[:3])
# direction of ring edges (CCW?) 
e=list(rs)[0]; print(Yx[e[0]],Yx[e[1]])
