import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
Y,C,F=load('../fix1/final_local.npz')
go(Y,C,F,'rail_corner',35,22,(0.25,0.25,4.55),0.22,0.17,1000,out=D+'pv_f1/')
go(Y,C,F,'rail_front',0,12,(0,0.33,4.50),0.40,0.15,1000,out=D+'pv_f1/')
