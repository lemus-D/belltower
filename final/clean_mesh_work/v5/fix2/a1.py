import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
Y,C,F=load('../fix1/final_local.npz'); print(len(Y),len(F), Y.min(0),Y.max(0))
P=Y[F]; cen=P.mean(1); ch=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
Cm=C[F].mean(1)
# teal
teal=(Cm[:,1]>Cm[:,0]+15)&(cen[:,2]>0.3)&(cen[:,2]<0.6)
print('teal faces',teal.sum()); u,c=np.unique(C[F[teal]].reshape(-1,3),axis=0,return_counts=True); o=np.argsort(-c)[:6]; print(u[o],c[o])
# ground
g=(P[:,:,2].max(1)<-0.04)
print('ground faces',g.sum())
for lo,hi in [(-0.2,-0.14),(-0.14,-0.1),(-0.1,-0.07),(-0.07,-0.04)]:
    m=(cen[:,2]>=lo)&(cen[:,2]<hi); print(lo,hi,m.sum(), 'cheb range',ch[m].min().round(3),ch[m].max().round(3))
# face area by cheb hist for z<-0.04 faces
m=g
h,e=np.histogram(ch[m],bins=np.arange(0,1.4,0.05)); print(list(zip(e[:-1].round(2),h)))
# z histogram of vertices cheb>0.74
vv=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
for lo,hi in [(0.74,0.9),(0.9,1.05),(1.05,1.3)]:
    mm=(vv>lo)&(vv<hi)&(Y[:,2]<0); print(lo,hi,np.unique(np.round(Y[mm,2],3),return_counts=True))
