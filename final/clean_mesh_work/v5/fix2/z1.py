import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
Y,C,F=load('../fix1/final_local.npz')
go(Y,C,F,'clk_zoom',0,0,(-0.085,0.36,3.43),0.09,0.09,700,out=D+'pv_f1/')
