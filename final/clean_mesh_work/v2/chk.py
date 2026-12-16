import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
d=np.load('cache/s1.npz'); Y,C,F=d['Y'],d['C'],d['F']
n,lab=components(F,len(Y))
for k in range(n):
    m=lab==k
    if m.sum()>100: print(k,m.sum(),Y[m].min(0),Y[m].max(0))
loops=boundary_loops(F,len(Y))
for l in sorted(loops,key=len)[::-1][:25]:
    P=Y[l]; print(len(l),P.mean(0).round(3),P.min(0).round(3),P.max(0).round(3))
