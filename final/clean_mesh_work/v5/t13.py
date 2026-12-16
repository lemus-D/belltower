import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
Y,C,F=load_v4()
# top-down height map of the base: triangles whose verts all lie below z=0.0
low=(Y[F,2]<0.0).all(1); Fl=F[low]; print('low tris',len(Fl))
W_=1400; hw=1.3; pix=2*hw/W_
c,g,d=render(Y,C,Fl,0,90,(0,0,-0.1),hw,hw,W_,dens=8)   # elev 90: camera above; screen up = ? 
np.save('t13_height.npy',d); saveimg('t13_top.png',c,g)
print(np.nanmin(d),np.nanmax(d))
