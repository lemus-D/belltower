import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
import comb
Y,C,F=load('../fix1/final_local.npz')
idx=np.load('vault_idx.npy'); keep=np.ones(len(F),bool); keep[idx]=False
s=np.load('vault_soup.npz'); v,c,f=comb.soup_to_mesh(s['P'],s['C'])
V=np.concatenate([Y,v]); CC=np.concatenate([C,c]); FF=np.concatenate([F[keep],f+len(Y)])
zc=V[FF][:,:,2].max(1); FF=FF[zc>0.3]
go(V,CC,FF,'ceil_below',0,-85,(0,0,0.4),0.85,0.85,1200,out=D+'pv_v/')
go(V,CC,FF,'ceil_zoom',20,-50,(0.2,0.55,0.45),0.25,0.2,900,out=D+'pv_v/')
