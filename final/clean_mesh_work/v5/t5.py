import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, scipy.ndimage as ndi
from render_close import FACE_AZ
W=360; hw=0.36; pix=2*hw/W
for key in FACE_AZ:
    d=np.load('t4_depth_%d_%d.npy'%key); H=d.shape[0]
    j,i=np.mgrid[0:H,0:W]; t=-hw+(i+0.5)*pix; zz=2.4+1.5-(j+0.5)*pix
    inner=(np.abs(t)<0.30)&(zz>1.05)&(zz<3.8)&np.isfinite(d)
    pl=np.median(d[inner&(d>0.33)&(d<0.355)]); 
    rec=(d<pl-0.006)&inner
    rec=ndi.binary_opening(rec,iterations=1); lab,n=ndi.label(ndi.binary_closing(rec,iterations=2))
    print(key,'plane %.4f'%pl, 'comps',n)
    for k in range(1,n+1):
        m=lab==k
        if m.sum()<25: continue
        ys,xs=np.nonzero(m); t0,t1=t[0,xs.min()]-pix/2,t[0,xs.max()]+pix/2; z1,z0=zz[ys.min(),0]+pix/2,zz[ys.max(),0]-pix/2
        print('  comp area=%5d t=[%.3f,%.3f] z=[%.3f,%.3f] centre=(%.3f,%.3f) w=%.3f h=%.3f depth_min=%.3f med=%.3f'%(m.sum(),t0,t1,z0,z1,(t0+t1)/2,(z0+z1)/2,t1-t0,z1-z0,pl-np.nanmin(d[m]),pl-np.nanmedian(d[m])))
