import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *
Y,C,F=load_v4(); z=Y[:,2]
FACES=[(0,1),(0,-1),(1,1),(1,-1)]
# outer extent profile
for ax,sg in FACES:
    t=Y[:,1-ax]; s=Y[:,ax]*sg
    print('FACE',ax,sg)
    for z0 in np.arange(-0.16,1.06,0.03):
        m=(z>=z0)&(z<z0+0.03)&(np.abs(t)<0.25)
        m2=(z>=z0)&(z<z0+0.03)&(np.abs(t)>0.30)&(np.abs(t)<0.7)
        if m.sum()>3 and m2.sum()>3: print('  z=%.2f n=%5d  centre-strip max=%.3f p90=%.3f | side-strip max=%.3f p95=%.3f'%(z0,m.sum(),s[m].max(),np.percentile(s[m],90),s[m2].max(),np.percentile(s[m2],95)))
