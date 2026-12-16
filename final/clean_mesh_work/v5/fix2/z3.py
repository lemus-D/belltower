import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
import comb
s=np.load('clocks_soup2.npz'); V,C,F=comb.soup_to_mesh(s['P'][:17402],s['C'][:17402])
go(V.astype(float),C,F,'clk2',0,0,(0,0.33,3.37),0.3,0.3,700,out=D+'pv_c/')
go(V.astype(float),C,F,'clk2_obl',25,25,(0,0.33,3.37),0.3,0.3,700,out=D+'pv_c/')
