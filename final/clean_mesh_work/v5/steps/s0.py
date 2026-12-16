import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
from load import load_v4
from render_close import render, saveimg
Y,C,F=load_v4()
np.save('Y.npy',Y); np.save('C.npy',C); np.save('F.npy',F)
print(Y.shape,F.shape, Y.min(0),Y.max(0))
ch=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
sel=(Y[:,2]<0.0)&(ch>0.6)
m=sel[F].all(1); F2=F[m]
print('tris',len(F2))
for az,el,name in [(0,89,'plan'),(0,25,'obl0'),(45,30,'obl45')]:
    c,g,d=render(Y,C,F2,az,el,(0,0,-0.1),1.3,1.3,1000)
    saveimg(f's0_{name}.png',c,g)
