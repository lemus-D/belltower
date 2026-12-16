import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np, lib
from PIL import Image
d=np.load('loc.npz'); Y=d['Y'].astype(np.float64);C=d['C'];F=d['F']
cen=Y[F].mean(1)
m=(cen[:,2]>0.2)&(cen[:,2]<0.8)
col,g,dep=lib.view(Y,C,F[m],0,-90,np.array([0,0,0.4]),0.85,0.85,900,ss=1,aoon=True)
Image.fromarray(col).save('vault_below.png')
