import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
Y,C,F=load('../fix1/final_local.npz')
P=Y[F]; cen=P.mean(1); Cv=C[F].astype(float); Cm=Cv.mean(1)
n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); ar=np.linalg.norm(n,axis=1)/2; n/=np.linalg.norm(n,axis=1)[:,None]+1e-30
flat=np.abs(n).max(1)>0.99999
ch=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
warm=((Cv[:,:,0]-Cv[:,:,2])>25).all(1)
reg=(cen[:,2]>-0.05)&(cen[:,2]<0.56)&(ch>0.34)&(ch<0.73)
cur=warm&reg&~flat
print('curved brick faces',cur.sum(),'area',ar[cur].sum(),' flat warm',(warm&reg&flat).sum())
C2=C.copy().astype(np.uint8)
v=np.unique(F[cur]); 
# debug: make separate colour by faces: use copy of verts
Y2=np.concatenate([Y,P[cur].reshape(-1,3)]); C3=np.concatenate([C,np.tile(np.array([[255,0,255]],np.uint8),(cur.sum()*3,1))])
F2=np.concatenate([F[~cur],(len(Y)+np.arange(cur.sum()*3)).reshape(-1,3)])
go(Y2,C3,F2,'curdbg',15,-12,(0.484,0.74,0.40),0.16,0.14,800,out=D+'pv_v/')
go(Y2,C3,F2,'curdbg_b',30,10,(0.3,0.6,0.25),0.5,0.4,800,out=D+'pv_v/')
