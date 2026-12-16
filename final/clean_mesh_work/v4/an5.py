import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
d=np.load('../v3/cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
Cf=C.astype(np.float32); lum=Cf@np.array([0.3,0.55,0.15],np.float32)
for ax,sg in ((0,1),(0,-1),(1,1),(1,-1)):
    t=1-ax
    base=(Y[:,2]>3.85)&(Y[:,2]<4.45)&(np.abs(Y[:,ax]*sg-0.345)<0.09)
    # wall plane: median of ax coordinate on pilaster zone
    wall=base&(np.abs(np.abs(Y[:,t])-0.13)<0.03)
    print('face',ax,sg,'wall coord median',np.median(Y[wall,ax]*sg))
    for name,lo,hi in (('arch',-0.12,0.12),('sideL',-0.30,-0.14),('sideR',0.14,0.30)):
        m=base&(Y[:,t]>lo)&(Y[:,t]<hi)&(lum<80)
        P=Y[m]
        print('  ',name,m.sum(),'t pct',np.percentile(P[:,t],[3,50,97]).round(3),'z pct',np.percentile(P[:,2],[3,50,97]).round(3),'depth pct',np.percentile(P[:,ax]*sg,[5,50,95]).round(3))
