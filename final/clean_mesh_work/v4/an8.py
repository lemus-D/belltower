import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
d=np.load('../v3/cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
ZB=4.545
keep=(Y[F,2]<ZB-1e-6).any(1); Y,C,F,_=compact(Y,C,F,keep)
print(len(Y),len(F))
lp=boundary_loops(F,len(Y)); print('loops',[(len(l),round(float(Y[l][:,2].mean()),3)) for l in lp][:20])
Q=Y[F]; cen=Q.mean(1); cheb=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
b=(cen[:,2]>3.8)&(cen[:,2]<4.5)
h,e=np.histogram(cheb[b],bins=30,range=(0,0.4)); print(list(zip(e[:-1].round(3),h)))
# interior faces
inn=b&(cheb<0.26); print('interior belfry faces',inn.sum())
b2=(cen[:,2]>3.0)&(cen[:,2]<3.8)
h,e=np.histogram(cheb[b2],bins=30,range=(0,0.4)); print('shaft',list(zip(e[:-1].round(3),h)))
