"""4-view triangle-sampled preview (colour on top, Lambert grey below) -- unlike vertex splatting, large flat triangles render solid.
usage: python -P -E full_preview.py <ply> <out.png> [corner]"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *
from PIL import Image
ply,out=sys.argv[1],sys.argv[2]; corner=len(sys.argv)>3
R,ce2=frame()
X,C,F=read_mesh(ply); Y=((X.astype(np.float64)-ce2)@R.T).astype(np.float32)
SIZE=1000; hlo,hhi=float(Y[:,2].min()),float(Y[:,2].max()); span=max(hhi-hlo,2.4); pix=span*1.02/SIZE
P0,P1,P2=Y[F[:,0]],Y[F[:,1]],Y[F[:,2]]; nrm=np.cross(P1-P0,P2-P0); area=np.linalg.norm(nrm,axis=1)/2; nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-20
n=np.clip(np.ceil(area/(pix*pix)*2.5),1,6000).astype(np.int64); idx=np.repeat(np.arange(len(F)),n)
rng=np.random.default_rng(0); u=rng.random((len(idx),1),dtype=np.float32); v=rng.random((len(idx),1),dtype=np.float32)
fl=(u+v)>1; u=np.where(fl,1-u,u); v=np.where(fl,1-v,v); w=1-u-v
Pt=P0[idx]*w+P1[idx]*u+P2[idx]*v; Cc=(C[F[idx,0]]*w+C[F[idx,1]]*u+C[F[idx,2]]*v).astype(np.uint8); Nn=nrm[idx]
rows=[[],[]]
for k in range(4):
    t=np.radians(90*k+(45 if corner else 0)); ax=np.array([np.cos(t),np.sin(t),0],np.float32); view=np.array([-np.sin(t),np.cos(t),0],np.float32)
    uu=Pt@ax; dd=Pt@view; hh=Pt[:,2]
    px=(uu/pix+SIZE/2).astype(np.int32); py=((hhi+0.05-hh)/pix).astype(np.int32)
    ok=(px>=0)&(px<SIZE)&(py>=0)&(py<SIZE); sel=np.nonzero(ok)[0]; sel=sel[np.argsort(-dd[sel],kind='stable')]
    light=0.6*view+0.5*np.array([0,0,1],np.float32)+0.4*ax; light/=np.linalg.norm(light)
    sh=np.clip(np.abs(Nn[sel]@light),0,1)*0.85+0.15
    col=np.full((SIZE,SIZE,3),255,np.uint8); gry=col.copy()
    col[py[sel],px[sel]]=Cc[sel]; gry[py[sel],px[sel]]=(sh[:,None]*np.array([235,232,225])).astype(np.uint8)
    rows[0].append(col); rows[1].append(gry)
Image.fromarray(np.concatenate([np.concatenate(r,1) for r in rows],0)).save(out); print('saved',out)
