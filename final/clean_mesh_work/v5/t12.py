import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
import scipy.ndimage as ndi
Y,C,F=load_v4()
W_=1600; hw=0.8; hh=0.5; cz=0.35; pix=2*hw/W_
for az in (0,90):
    c,g,d=render(Y,C,F,az,0,(0,0,cz),hw,hh,W_,dens=8)
    empty=~np.isfinite(d); empty=ndi.binary_opening(empty,iterations=2)
    lab,n=ndi.label(empty)
    print('az',az)
    for k in range(1,n+1):
        m=lab==k
        if m.sum()<2000: continue
        ys,xs=np.nonzero(m)
        if ys.min()==0: continue
        t0,t1=-hw+xs.min()*pix,-hw+(xs.max()+1)*pix; z1,z0=cz+hh-ys.min()*pix,cz+hh-(ys.max()+1)*pix
        print(' opening t=[%.3f,%.3f] z=[%.3f,%.3f] area=%.4f'%(t0,t1,z0,z1,m.sum()*pix*pix))
        # width vs z
        for zz in np.arange(z0+0.01,z1,0.03):
            row=int((cz+hh-zz)/pix); xx=np.nonzero(m[row])[0]
            if len(xx): print('    z=%.3f  t=[%.3f,%.3f] w=%.3f'%(zz,-hw+xx.min()*pix,-hw+(xx.max()+1)*pix,(xx.max()+1-xx.min())*pix))
