import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, load
Y,C,F=load.load_v4()
np.save('w/v4_local.npy',Y)
sel=(Y[:,1]>0.3)&(np.abs(Y[:,0])<0.8)
for t in [0.2,0.27,0.0,0.484,0.65,0.71]:
    m=sel&(np.abs(Y[:,0]-t)<0.005)
    print('t=',t)
    z=Y[m,2];y=Y[m,1]
    out=[]
    for z0 in np.arange(-0.1,1.0,0.02):
        k=(z>=z0)&(z<z0+0.02)
        if k.any(): out.append('%.2f:%.3f'%(z0,np.percentile(y[k],90)))
    print(' '.join(out))
