import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np, lib
from PIL import Image
d=np.load('loc.npz'); Y=d['Y'].astype(np.float64);C=d['C'];F=d['F']
cen=Y[F].mean(1)
# underside: remove plaza ground slab (z<-0.1) 
m=(cen[:,2]>-0.1)&(cen[:,2]<0.8)
col,g,dep=lib.view(Y,C,F[m],0,-90,np.array([0,0,0.4]),0.85,0.85,900,ss=1,aoon=False)
Image.fromarray(col).save('underside.png')
# oblique view from outside into front bay, from below slightly
m2=(cen[:,2]>-0.2)&(cen[:,2]<1.0)
col,g,dep=lib.view(Y,C,F[m2],0,10,np.array([0,0.5,0.3]),0.5,0.4,900,ss=1,aoon=False)
Image.fromarray(col).save('arcade_front.png')
