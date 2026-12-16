import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
Y,C,F=load('../fix1/final_local.npz')
zc=Y[F][:,:,2].max(1)
m=zc>0.3
F2=F[m]
go(Y,C,F2,'ceil_below',0,-85,(0,0,0.4),0.85,0.85,800,out=D+'pv_f1/')
go(Y,C,F2,'ceil_obl',30,-35,(0.3,0.3,0.4),0.7,0.5,800,out=D+'pv_f1/')
# plan cut: remove z>0.3
m2=Y[F][:,:,2].min(1)<0.3
go(Y,C,F[m2],'plan_top',0,89,(0,0,0.0),0.9,0.9,800,out=D+'pv_f1/')
