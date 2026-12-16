import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
from render_close import render, saveimg
from PIL import Image
Y=np.load('Y.npy');C=np.load('C.npy');F=np.load('F.npy')
ch=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
sel=(Y[:,2]<-0.04)&(ch>0.6); F2=F[sel[F].all(1)]
# +y side landing close plan; az=0 looks at +y face
c,g,d=render(Y,C,F2,0,89,(0,0.9,-0.1),0.45,0.30,1400)
c2=np.clip((c.astype(float)-120)*1.8,0,255).astype(np.uint8)
saveimg('s2_land.png',c,c2)
