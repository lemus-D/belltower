import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
d=np.load('cache/s6b.npz'); Y,C,F=d['Y'],d['C'],d['F']
lp=boundary_loops(F,len(Y)); lp.sort(key=len,reverse=True)
for l in lp[:40]:
    P=Y[l]; per=np.linalg.norm(P-np.roll(P,1,0),axis=1).sum()
    print(len(l),'per %.2f'%per,'ctr',P.mean(0).round(2),'min',P.min(0).round(2),'max',P.max(0).round(2))
yel=(C[:,0]>140)&(C[:,1]>110)&(C[:,2]<70)&(C[:,0]>C[:,2]+80)
print('yellow verts',yel.sum(),Y[yel].mean(0) if yel.sum() else None, Y[yel].min(0) if yel.sum() else None, Y[yel].max(0) if yel.sum() else None)
