import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
d=np.load('../v3/cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
for ax,sg in ((0,1),(0,-1),(1,1),(1,-1)):
    t=1-ax
    base=(Y[:,2]>3.97)&(Y[:,2]<4.1)&(np.abs(Y[:,ax]*sg-0.31)<0.1)
    bins=np.arange(-0.34,0.341,0.01); out=[]
    for a,b in zip(bins[:-1],bins[1:]):
        m=base&(Y[:,t]>=a)&(Y[:,t]<b)
        out.append(np.median(Y[m,ax]*sg) if m.sum()>3 else np.nan)
    print(ax,sg,' '.join('%d'%round((v-0.30)*1000) if v==v else 'x' for v in out))
