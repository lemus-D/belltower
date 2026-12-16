import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
d=np.load('cache/s2a.npz'); Y,F=d['Y'],d['F']; nv=len(Y)
E=edges_of(F); fw=E[:,0].astype(np.int64)*nv+E[:,1]; bw=E[:,1].astype(np.int64)*nv+E[:,0]
keys=np.sort(fw); pos=np.searchsorted(keys,bw); pos[pos>=len(keys)]=len(keys)-1; has=keys[pos]==bw
B=E[~has]; print('half-edges without reverse',len(B))
P=Y[B[:,0]]; 
print('by region: ground', (P[:,2]<-0.1).sum(), 'deck',((P[:,2]>0.85)&(P[:,2]<1.0)).sum(),'belfry',((P[:,2]>4.5)&(P[:,2]<4.8)).sum(), 'other',len(B))
# repeated directed edges (same direction twice)
u,c=np.unique(fw,return_counts=True); print('directed edges used twice',(c>1).sum())
bad=u[c>1]; a=bad//nv; print('their h range',Y[a,2].min(),Y[a,2].max(), 'at floor',(Y[a,2]<-0.1).sum())
