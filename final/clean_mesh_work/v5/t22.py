import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
Y,C,F=load_v4()
W_=2000; hw=0.8; hh=0.4; cz=0.40; pix=2*hw/W_
c,g,d=render(Y,C,F,0,0,(0,0,cz),hw,hh,W_,dens=10)
np.save('t22_front_depth.npy',d)
def row(zz):
    r=int((cz+hh-zz)/pix); return d[r]
print('depth(y) along t at several heights (median over 3px bins of 0.02)')
for zz in (0.10,0.30,0.54,0.60,0.64):
    r=row(zz); out=[]
    for t0 in np.arange(-0.76,0.76,0.02):
        i0=int((t0+hw)/pix); seg=r[i0:i0+int(0.02/pix)]
        out.append('%.2f:%s'%(t0,'--' if not np.isfinite(seg).any() else '%.3f'%np.nanmedian(seg)))
    print('z=%.2f'%zz,' '.join(out))
