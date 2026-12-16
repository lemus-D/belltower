import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5"); sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np, load
from geom import *
X,C,F=load.read_ply(V5+'v5_step2.ply'); Y=load.to_local(X)
print(len(Y),len(F))
for z0 in np.arange(3.6,4.62,0.03):
    m=(Y[:,2]>=z0)&(Y[:,2]<z0+0.03)
    P=Y[m]
    out=[]
    for k in range(4):
        h=P@NV[k]; t=P@RV[k]; sel=np.abs(t)<0.2
        out.append('%.3f/%.3f'%(np.percentile(h[sel],5),h[sel].max()) if sel.sum() else '-')
    print('%.2f'%z0,m.sum(),out)
print('s(ZT)',[s_of(k,3.715) for k in range(4)])
