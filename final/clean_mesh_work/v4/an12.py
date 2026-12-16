import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
d=np.load('cache/s6e.npz'); Y,C,F=d['Y'],d['C'],d['F']
Cf=C.astype(int)
yel=(Cf[:,0]-Cf[:,2]>55)&(Cf[:,1]-Cf[:,2]>35)&(Cf[:,0]>120)&(Y[:,2]<1.0)
print(yel.sum())
P=Y[yel]
if len(P):
    print(P.min(0),P.max(0)); 
    ch=np.maximum(abs(P[:,0]),abs(P[:,1])); print(np.percentile(ch,[0,50,100]))
    from scipy.cluster.vq import kmeans2
    c,l=kmeans2(P,6,seed=1,minit='++'); 
    for k in range(6): print(k,(l==k).sum(),c[k].round(2))
