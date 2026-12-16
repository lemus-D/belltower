import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
Y,C,F=load('../fix1/final_local.npz')
P=Y[F]; cen=P.mean(1); Cm=C[F].mean(1).astype(float)
n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); ar=np.linalg.norm(n,axis=1)/2; n/=np.linalg.norm(n,axis=1)[:,None]+1e-30
teal=(Cm[:,1]>Cm[:,0]+15)&(cen[:,2]>0.3)&(cen[:,2]<0.6)&(C[F][:,:,1]==146).all(1)
print('teal',teal.sum(),'area',ar[teal].sum())
st=teal&(abs(n[:,2])<0.6); print('steep teal area',ar[st].sum(), 'frac', ar[st].sum()/ar[teal].sum())
print('teal z range',cen[teal,2].min(),cen[teal,2].max(), 'cheb range', np.maximum(abs(cen[teal,0]),abs(cen[teal,1])).min(),np.maximum(abs(cen[teal,0]),abs(cen[teal,1])).max())
# tan ring colours
low=(cen[:,2]<0.8)&(cen[:,2]>0.3)
tan=low&(Cm[:,0]>140)&(Cm[:,0]-Cm[:,2]>55)&(Cm[:,1]>100)
print('tan faces',tan.sum(), Cm[tan].mean(0), Cm[tan].min(0),Cm[tan].max(0))
# edge length of teal faces
e=np.linalg.norm(P[teal][:,1]-P[teal][:,0],axis=1); print('teal edge med',np.median(e), 'area per face', ar[teal].mean())
