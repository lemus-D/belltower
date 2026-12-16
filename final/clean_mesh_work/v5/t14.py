import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
d=np.load('t13_height.npy'); h=d-0.1; W_=d.shape[0]; hw=1.3; pix=2*hw/W_
j,i=np.mgrid[0:W_,0:W_]; x=-hw+(i+.5)*pix; y=-(-hw+(j+.5)*pix)   # y flipped (screen up = -y)
cheb=np.maximum(abs(x),abs(y))
for name,sel in (('all',np.ones_like(cheb,bool)),('+x',(x>abs(y)+0.02)),('-x',(-x>abs(y)+0.02)),('+y',(y>abs(x)+0.02)),('-y',(-y>abs(x)+0.02))):
    print(name)
    prev=None
    for s0 in np.arange(0.70,1.14,0.01):
        m=sel&(cheb>=s0)&(cheb<s0+0.01)&np.isfinite(h)&(np.abs(x if 'y' in name else y)<0.5 if name!='all' else True)
        if m.sum()>30: print('  s=%.2f med h=%.3f p10=%.3f p90=%.3f n=%d'%(s0,np.median(h[m]),*np.percentile(h[m],[10,90]),m.sum()))
