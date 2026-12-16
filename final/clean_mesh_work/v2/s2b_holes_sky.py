"""Stage 2b: fill tiny holes (ear clipping), repaint sky-coloured vertices by diffusing neighbouring surface colour."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
import scipy.sparse as sp
d=np.load('cache/s2a.npz'); Y,C,F=d['Y'],d['C'],d['F']
loops=boundary_loops(F,len(Y)); tris=[]; nf=0
for l in loops:
    P=Y[l]; per=np.linalg.norm(P-np.roll(P,1,0),axis=1).sum()
    if per<0.10 and 3<=len(l)<=80:
        tris+=fill_loop(Y,l); nf+=1
print('small holes filled',nf,'of',len(loops),'tris',len(tris))
if tris: F=np.concatenate([F,np.array(tris,np.int32)])
nv=len(Y)
i,j=adjacency(F,nv); A=sp.csr_matrix((np.ones(len(i),np.float32),(i,j)),shape=(nv,nv))
Cf=C.astype(np.int16); h=Y[:,2]; cheb=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
sky=(Cf[:,2]>Cf[:,0]+14)&(Cf.sum(1)>420)
clock=(h>2.9)&(h<3.75)&(cheb<0.40)
sky&=~clock
print('sky verts',sky.sum())
s=sky.astype(np.float32)
for _ in range(2): s=((A@s)>0)|(s>0); s=s.astype(np.float32)
sky=s>0; print('sky after dilation',sky.sum())
known=(~sky).astype(np.float32); Cc=C.astype(np.float32)*known[:,None]
for it in range(120):
    cnt=A@known; acc=A@Cc
    upd=(known==0)&(cnt>0)
    if not upd.any(): break
    Cc[upd]=acc[upd]/cnt[upd,None]; known[upd]=1
    Cc=Cc*known[:,None]
print('diffusion iters',it)
C2=np.clip(Cc,0,255).astype(np.uint8); C2[known==0]=C[known==0]
np.savez('cache/s2.npz',Y=Y,C=C2,F=F)
