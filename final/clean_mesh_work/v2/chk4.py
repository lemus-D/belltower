import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
d=np.load('cache/s2a.npz'); Y,F=d['Y'],d['F']; nv=len(Y)
loops=boundary_loops(F,nv)
for l in sorted(loops,key=len)[::-1][:8]:
    P=Y[l]; r=np.hypot(P[:,0],P[:,1]); print(len(l),'h %.3f..%.3f'%(P[:,2].min(),P[:,2].max()),'r %.3f..%.3f'%(r.min(),r.max()), 'sgn',loop_orient_sign(P[:,:2]))
