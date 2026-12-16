import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np
from geom import *
pr=np.load(S2+'prep.npz'); Y=pr['Y']; FL=pr['FL']
P=Y[FL]; zmin=P[:,:,2].min(1); zmax=P[:,:,2].max(1)
cheb=np.maximum(np.abs(P[:,:,0]),np.abs(P[:,:,1])).max(1)
stub=(zmin>=0.92995)&(cheb<0.36)&((zmax-zmin)>1e-4)
print('stub faces',stub.sum())
Fr=FL[~stub]
key=np.round(Y/1e-6).astype(np.int64); uk,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
Fw=inv[Fr]; e=np.sort(np.concatenate([Fw[:,[0,1]],Fw[:,[1,2]],Fw[:,[2,0]]]),1); ue,c=np.unique(e,axis=0,return_counts=True); b=ue[c==1]
Pb=uk[np.unique(b)]*1e-6
print('boundary verts',len(Pb),'z',Pb[:,2].min(),Pb[:,2].max())
R={'+x':0.34741,'-x':-0.34888,'+y':0.34987,'-y':-0.34631}
on=(np.abs(Pb[:,0]-R['+x'])<2e-6)|(np.abs(Pb[:,0]-R['-x'])<2e-6)|(np.abs(Pb[:,1]-R['+y'])<2e-6)|(np.abs(Pb[:,1]-R['-y'])<2e-6)
print('on RECT lines',on.sum(),'off',(~on).sum()); print(Pb[~on][:10])
# what do the stub faces include above 1.0 off-plane (windows etc.)? faces with cheb>0.36 touching?
ch2=np.maximum(np.abs(P[:,:,0]),np.abs(P[:,:,1])).min(1)
other=(zmin>=0.92995)&(~stub)&(ch2<0.36); print('faces partly inside footprint not removed', other.sum())
print('loop z noise:', np.unique(np.round(Pb[on][:,2],6))[:10])
