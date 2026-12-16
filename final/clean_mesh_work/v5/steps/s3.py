import numpy as np
Y=np.load('Y.npy');F=np.load('F.npy')
P=Y[F]; cen=P.mean(1); ch=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
z=cen[:,2]
allv=np.maximum(abs(P[:,:,0]),abs(P[:,:,1]))
print('tris ch>0.745 z>-0.045 & z<0.2:', ((ch>0.745)&(z>-0.045)&(z<0.2)).sum())
k=(ch>0.745)&(z>-0.045)&(z<0.3)
print(' z range',z[k].min() if k.any() else None, z[k].max() if k.any() else None, ch[k].min() if k.any() else None, ch[k].max() if k.any() else None)
for lo,hi in [(0.30,0.5),(0.5,0.7),(0.7,0.735),(0.735,0.745),(0.745,0.8),(0.8,0.9),(0.9,1.0),(1.0,1.2)]:
    for zl,zh in [(-0.2,-0.1),(-0.1,-0.06),(-0.06,-0.03),(-0.03,0.0),(0.0,0.3)]:
        n=((ch>=lo)&(ch<hi)&(z>=zl)&(z<zh)).sum()
        print(f'ch[{lo},{hi}) z[{zl},{zh}) {n}',end=' | ')
    print()
# anything at cheb>0.745 of height z>=-0.045 : where
k=(ch>0.745)&(z>-0.045)
print(k.sum(), np.c_[cen[k][:10]])
