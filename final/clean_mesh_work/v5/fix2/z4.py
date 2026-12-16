import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
import comb
s=np.load('clocks_soup2.npz'); V,C,F=comb.soup_to_mesh(s['P'][:17376],s['C'][:17376])
go(V.astype(float),C,F,'clk2_z',0,0,(0.07,0.33,3.43),0.10,0.10,700,out=D+'pv_c/')
