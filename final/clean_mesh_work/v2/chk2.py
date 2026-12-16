import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
d=np.load('cache/s1.npz'); Y,C,F=d['Y'],d['C'],d['F']
loops=boundary_loops(F,len(Y)); print(len(loops))
for l in sorted(loops,key=len)[::-1]:
    P=Y[l]
    if len(l)<30: continue
    r=np.hypot(P[:,0],P[:,1]); per=np.linalg.norm(P-np.roll(P,1,0),axis=1).sum()
    print(len(l),'perim %.3f'%per,'h %.3f..%.3f'%(P[:,2].min(),P[:,2].max()),'r %.3f..%.3f'%(r.min(),r.max()))
