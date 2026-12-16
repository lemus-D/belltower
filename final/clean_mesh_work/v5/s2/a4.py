import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np
from geom import *
d=np.load(V5+'w/final_local.npz'); r=d['rec']; F=d['F'].astype(np.int64)
Y=np.c_[r['x'],r['y'],r['z']].astype(np.float64)
used=np.unique(F); P=Y[used]
on=np.zeros(len(P),bool)
for k in range(4):
    dd=P@NV[k]-RECT[NAMES[k]]; on|=(np.abs(dd)<2e-6)&(np.abs(P@RV[k])<0.345)
sel=on&(P[:,2]>0.5)&(P[:,2]<1.2)
z=P[sel,2]; print('on-plane verts',sel.sum(),'z min',z.min())
h,e=np.histogram(z,bins=np.arange(0.5,1.2,0.02)); print(list(zip(np.round(e[:-1],2),h)))
