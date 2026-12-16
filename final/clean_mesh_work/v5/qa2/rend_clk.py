import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np, json, lib
from PIL import Image
d=np.load('loc.npz'); Y=d['Y'].astype(np.float64);C=d['C'];F=d['F']
reg=json.load(open('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/regions.json'))['clocks']
azs=[0,90,180,270]; ims=[]
for k in range(4):
    ce=np.array(reg[k]['centre_local'])
    m=np.all(np.abs(Y[F]-ce)<0.6,axis=2).any(1)
    col,g,dep=lib.view(Y,C,F[m],azs[k],0,ce,0.3,0.3,500,ss=2,aoon=False)
    ims.append(col)
Image.fromarray(np.concatenate(ims,1)).save('clocks4.png')
for k in range(4): Image.fromarray(ims[k]).save('clock%d.png'%k)
print(ims[0].shape)
