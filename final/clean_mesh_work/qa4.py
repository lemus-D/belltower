import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work"); sys.path.insert(0,"C:/Colmap/belltower_proj/recon")
import numpy as np
from qa_common import *
import tower_frame as tf
c1,u1,r1=tf.tower_frame()
P,C,T=read_ply('bell_tower_mesh_clean_v2.ply')
h,r=tf.cyl(P,c1,u1)
print('top verts by h:')
for lo in np.arange(5.0,6.3,0.1):
    m=(h>=lo)&(h<lo+0.1)
    if m.sum(): 
        cc=C[m].mean(0); print('h %.1f n=%6d r max %.3f med %.3f meancolor %s'%(lo,m.sum(),r[m].max(),np.median(r[m]),cc.round(0)))
m=h>5.95; print('finial-ish verts',m.sum(),'colour mean',C[m].mean(0).round(0),'colour std',C[m].std(0).round(0))
# colour sanity
print('colour min/max',C.min(0),C.max(0),'mean',C.mean(0).round(1))
Cf=C.astype(float); mx=Cf.max(1); mn=Cf.min(1); sat=(mx-mn)/np.maximum(mx,1)
print('black (<20):',(mx<20).sum(),' white(>=245 all):',(mn>=245).sum())
sky=(C[:,2]>C[:,0]+25)&(C[:,2]>150)
print('sky-like bluish verts',sky.sum(),' of which h>0.5:',(sky&(h>0.5)).sum())
green=(C[:,1]>C[:,0]+25)&(C[:,1]>C[:,2]+25); print('green verts',green.sum(),'h range',h[green].min() if green.any() else None, h[green].max() if green.any() else None)
# vertex neighbour colour speckle: edges with big colour diff
T0=T
dc=np.abs(Cf[T[:,0]]-Cf[T[:,1]]).max(1); print('edge colour diff >100:',(dc>100).sum(),' >150',(dc>150).sum(), 'of',len(T))
# normals
a,b,c=P[T[:,0]],P[T[:,1]],P[T[:,2]]
n=np.cross(b-a,c-a); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
ctr=(a+b+c)/3; q=ctr-c1; hh=q@u1; rad=q-np.outer(hh,u1); rl=np.linalg.norm(rad,axis=1,keepdims=True); rad/=np.maximum(rl,1e-9)
dot=(n*rad).sum(1)
# shaft exterior: h 1.2..3.6, only faces on outer hull ~ r>0.4 and normals mostly horizontal
mk=(hh>1.3)&(hh<3.6)&(np.abs(n@u1)<0.5)&(rl[:,0]>0.3)
print('shaft side faces',mk.sum(),'outward frac',(dot[mk]>0).mean().round(4),' strongly inward (<-0.5):',(dot[mk]<-0.5).sum())
# check inward faces location
inw=np.where(mk&(dot<-0.5))[0]
if len(inw): print(' inward faces h med',np.median(hh[inw]),'r med',np.median(rl[inw]),'ctr',ctr[inw].mean(0))
# spire cone
ms=(hh>5.6)&(hh<6.0); print('spire faces',ms.sum(),'normal·up pct',np.percentile(n[ms]@u1,[5,50,95]).round(2),'outward radial frac',(dot[ms]>0).mean().round(3))
# up-facing normals: top faces should have n·up>0 for decks. fraction of faces with n.up<-0.9 at top surfaces?
# roof deck (h 0.5-0.7) up facing
md=(hh>0.55)&(hh<0.8)&(np.abs(n@u1)>0.9); print('deck/horizontal faces h0.55-0.8',md.sum(),'up-facing frac',((n@u1)[md]>0).mean().round(3))
fl=(hh<-0.12)&(np.abs(n@u1)>0.9); print('floor faces',fl.sum(),'up-facing frac',((n@u1)[fl]>0).mean().round(3),'(expect up if closed floor bottom faces down)')
# local flip: face normal vs neighbour averaged normal, via shared edges
from scipy.sparse import coo_matrix
nF=len(T); E=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); fid=np.tile(np.arange(nF),3)
Es=np.sort(E,1); nV=len(P); key=Es[:,0]*nV+Es[:,1]; o=np.argsort(key); ks=key[o]; fs=fid[o]
pair=np.where(ks[1:]==ks[:-1])[0]; f0=fs[pair]; f1=fs[pair+1]
cosn=(n[f0]*n[f1]).sum(1); print('adjacent face normal dot < -0.5 (sharp fold/flip):',(cosn<-0.5).sum(),' < 0:',(cosn<0).sum(),' < -0.9',(cosn<-0.9).sum())
bad=np.concatenate([f0[cosn<-0.9],f1[cosn<-0.9]]); 
if len(bad):
    qq=ctr[bad]-c1; print(' fold faces h pct',np.percentile(qq@u1,[0,25,50,75,100]).round(2))
np.save('qa_fold_ctr.npy',ctr[bad] if len(bad) else np.zeros((0,3)))
