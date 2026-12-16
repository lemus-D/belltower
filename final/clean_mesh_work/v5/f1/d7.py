import numpy as np
d=np.load('d4.npz'); Yw=d['Yw'];Fw=d['Fw'];lab=d['lab']
c0=np.array([-0.024,0.332,3.372])
main=np.nonzero(lab==0)[0]
V=np.unique(Fw[main]); P=Yw[V]
r=np.hypot(P[:,0]-c0[0],P[:,2]-c0[2]); m=(r<0.3)&(P[:,1]>0.25)&(P[:,1]<0.4)
print(m.sum())
import collections
print(sorted(collections.Counter(zip(np.round(r[m],3),np.round(P[m,1],3))).items(), key=lambda kv:-kv[1])[:30])
