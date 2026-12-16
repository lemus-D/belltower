import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
d=np.load('cache/s6e.npz'); Y,C,F=d['Y'],d['C'],d['F']
ch=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
m=(ch>0.60)&(Y[:,2]>0.85)&(Y[:,2]<1.4)
h,e=np.histogram(Y[m,2],bins=28,range=(0.85,1.4)); print(list(zip(e[:-1].round(3),h)))
# radial profile of cheb at top: for z in bands
for z0 in (0.95,1.0,1.05,1.1,1.15,1.2):
    mm=(abs(Y[:,2]-z0)<0.01)&(ch>0.5); print(z0, np.percentile(ch[mm],[2,25,50,75,98]).round(3) if mm.sum() else None, mm.sum())
