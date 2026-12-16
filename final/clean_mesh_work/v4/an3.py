import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *; from rend import *
from PIL import Image
d=np.load('../v3/cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
sel=(Y[F,2].max(1)<1.5)
Fb=F[sel]
c1,g1=render(Y,C,Fb,30,-0.3,1.5,1.1,900,elev=35)
c2,g2=render(Y,C,Fb,30,-0.5,1.3,1.1,900,elev=-15)
Image.fromarray(np.concatenate([np.concatenate([c1,g1],1),np.concatenate([c2,g2],1)],0)).save('an3.png')
