import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
import comb
Y,C,F=load('../fix1/final_local.npz')
idx=np.load('loggia_idx.npy'); keep=np.ones(len(F),bool); keep[idx]=False
s=np.load('loggia_soup.npz'); v,c,f=comb.soup_to_mesh(s['P'],s['C'])
V=np.concatenate([Y,v]); CC=np.concatenate([C,c]); FF=np.concatenate([F[keep],f+len(Y)])
np.savez('tmp_v2.npz',V=V,C=CC,F=FF)
go(V,CC,FF,'arch_a',15,-12,(0.484,0.74,0.40),0.16,0.14,1000,out=D+'pv_v2/')
go(V,CC,FF,'arch_b',50,-25,(0.55,0.70,0.40),0.20,0.16,1000,out=D+'pv_v2/')
