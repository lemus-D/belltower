import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
import comb
Y,C,F=load('../fix1/final_local.npz')
go(Y,C,F,'arch_a',15,-12,(0.484,0.74,0.40),0.16,0.14,1000,out=D+'pv_v/')
go(Y,C,F,'arch_b',50,-25,(0.55,0.70,0.40),0.20,0.16,1000,out=D+'pv_v/')
