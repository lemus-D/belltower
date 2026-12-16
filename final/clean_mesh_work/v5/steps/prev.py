import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
from render_close import render, saveimg
Y=np.load('Y.npy');C=np.load('C.npy');F=np.load('F.npy')
Pv=np.load('part_local_V.npy');Pf=np.load('part_F.npy');Pc=np.load('part_C.npy')
# part alone
views=[(0,89,(0,0,-0.1),1.25,1.25,'plan'),(20,28,(0,0,-0.1),1.2,0.5,'obl20'),(45,32,(0,0,-0.1),1.2,0.55,'obl45')]
for az,el,cen,hw,hh,nm in views:
    c,g,d=render(Pv,Pc,Pf,az,el,cen,hw,hh,1000)
    saveimg(f'p_{nm}.png',c,g)
# rule
cen=Y[F].mean(1); ch=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
rep=(ch>=0.742)&(cen[:,2]<-0.03)
print('v4 tris replaced',rep.sum(),'of',len(F))
np.save('rep_mask.npy',rep)
Fk=F[~rep]
Y2=np.concatenate([Y,Pv]);C2=np.concatenate([C,Pc]);F2=np.concatenate([Fk,Pf+len(Y)])
# merged: crop to low region
low=(Y2[:,2]<0.95)
Fm=F2[low[F2].all(1)]
for az,el,cen_,hw,hh,nm in [(20,22,(0,0,0.25),1.25,0.7,'m_obl20'),(45,25,(0,0,0.25),1.25,0.7,'m_obl45'),(200,15,(0,0,0.2),1.0,0.5,'m_front')]:
    c,g,d=render(Y2,C2,Fm,az,el,cen_,hw,hh,1000)
    saveimg(f'{nm}.png',c,g)
