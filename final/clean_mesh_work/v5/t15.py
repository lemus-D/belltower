import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
d=np.load('t13_height.npy'); h=d-0.1; W_=d.shape[0]; hw=1.3; pix=2*hw/W_
j,i=np.mgrid[0:W_,0:W_]; x=-hw+(i+.5)*pix; y=-(-hw+(j+.5)*pix); cheb=np.maximum(abs(x),abs(y))
for a,b in ((0.0,0.30),(0.30,0.36),(0.36,0.45),(0.45,0.6),(0.6,0.70),(0.70,0.74)):
    m=(cheb>=a)&(cheb<b)&np.isfinite(h); print('cheb %.2f-%.2f: n=%d h med %.3f p5 %.3f p95 %.3f'%(a,b,m.sum(),np.median(h[m]),*np.percentile(h[m],[5,95])))
# floor map in loggia: coarse grid of median h
m=(cheb>0.36)&(cheb<0.72)
H=np.where(m,h,np.nan)
print('floor hist'); hh_,e=np.histogram(h[m&np.isfinite(h)],bins=np.arange(-0.16,0.0,0.005)); 
for k,v in enumerate(hh_): print('  %.3f %d'%(e[k],v))
