import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *
Y,C,F=load_v4(); z=Y[:,2]
def planes(z0,z1,tmax=0.28,smin=0.25,smax=0.45):
    r={}
    for ax,sg in [(0,1),(0,-1),(1,1),(1,-1)]:
        t=Y[:,1-ax]; s=Y[:,ax]*sg
        m=(z>z0)&(z<z1)&(np.abs(t)<tmax)&(s>smin)&(s<smax)
        # mode via histogram
        h,e=np.histogram(s[m],bins=np.arange(smin,smax,0.001)); k=h.argmax(); r[(ax,sg)]=(float(e[k]+0.0005),float(np.median(s[m])),int(m.sum()))
    return r
print('shaft 1.7-2.0',planes(1.7,2.0)); print('shaft 2.3-2.6',planes(2.3,2.6)); print('shaft 1.1-1.4',planes(1.1,1.4)); print('shaft3.55-3.75',planes(3.55,3.75))
print('belfry 3.9-4.2 (cornice/pilasters)',planes(3.9,4.2,0.3,0.25,0.4))
# axis offset of shaft: faces
