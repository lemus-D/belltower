import sys; sys.path.insert(0, "C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s2")
import numpy as np
from geom import *
pr=np.load(S2+'prep.npz'); Y=pr['Y']; C=pr['C']; FL=pr['FL']
P=Y[FL]; cen=P.mean(1); cheb=np.maximum(np.abs(P[:,:,0]),np.abs(P[:,:,1])).max(1)
m=(P[:,:,2]>0.9299).all(1)&(cheb<0.36)
print('stub faces (all verts z>0.93, cheb<0.36):',m.sum())
# verify nothing else in that region: faces with any vertex z>0.9299 and cheb<0.36 but not all
m2=(P[:,:,2]>0.9299).any(1)&(cheb<0.36)&~m
print('straddling', m2.sum())
zs=np.unique(np.round(P[m][:,:,2],4)); print('z levels of stub verts (first 40)', zs[:40])
# boundary loop of remaining mesh within region
Fr=FL[~m]
key=np.round(Y/1e-6).astype(np.int64); uk,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
Fw=inv[Fr]
e=np.sort(np.concatenate([Fw[:,[0,1]],Fw[:,[1,2]],Fw[:,[2,0]]]),1); ue,c=np.unique(e,axis=0,return_counts=True); b=ue[c==1]
Pb=uk[np.unique(b)]*1e-6
print('boundary verts',len(Pb),'z range',Pb[:,2].min(),Pb[:,2].max())
for k in range(4):
    d=Pb@NV[k]-s_of(k,Pb[:,2]); print(NAMES[k],(np.abs(d)<2e-6).sum())
# wall faces: in-plane
ang=[]
for k in range(4):
    d=P@NV[k]-s_of(k,P[:,:,2]); inpl=(np.abs(d)<2e-6).all(1)&m; print(NAMES[k],'in-plane stub faces',inpl.sum())
