import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
d=np.load('cache/s2a.npz'); Y,F=d['Y'],d['F']; nv=len(Y)
E=edges_of(F); fw=E[:,0].astype(np.int64)*nv+E[:,1]; bw=E[:,1].astype(np.int64)*nv+E[:,0]
keys=np.sort(fw); pos=np.searchsorted(keys,bw); pos[pos>=len(keys)]=len(keys)-1; has=keys[pos]==bw
B=E[~has]; fl=B[Y[B[:,0],2]<-0.1]
print(len(B),len(fl))
a=Y[fl[:,0]]; b=Y[fl[:,1]]
r=np.hypot(a[:,0],a[:,1]); print('r hist',np.histogram(r,bins=[0,0.5,0.7,0.9,1.1,1.3,1.6,2])[0])
# ring vertex ids >= index of ring start: are they in F twice same direction?
u,c=np.unique(fw,return_counts=True); print('dup directed',(c>1).sum())
bad=u[c>1]; ba=bad//nv; bb=bad%nv; print(np.hypot(Y[ba,0],Y[ba,1])[:10], Y[ba,2][:5], Y[bb,2][:5])
