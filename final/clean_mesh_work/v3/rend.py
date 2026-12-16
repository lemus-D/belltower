"""Ortho triangle-sampled renderer in the tower frame. render(Y,C,F,az,h0,h1,hw,W,ctr=(0,0),mode) -> colour img, shaded img"""
import numpy as np
from PIL import Image
DENS=8
def render(Y,C,F,az,h0,h1,hw,W,elev=0.0,cx=0.0,seed=0):
    pix=2*hw/W; H=int((h1-h0)/pix)
    sel=np.nonzero(((Y[F,2]>h0-0.05)&(Y[F,2]<h1+0.05)).any(1))[0] if elev==0 else np.arange(len(F))
    Fs=F[sel]; P0,P1,P2=Y[Fs[:,0]],Y[Fs[:,1]],Y[Fs[:,2]]
    nrm=np.cross(P1-P0,P2-P0); area=np.linalg.norm(nrm,axis=1)/2; nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-20
    me=np.maximum(np.maximum(np.linalg.norm(P1-P0,axis=1),np.linalg.norm(P2-P1,axis=1)),np.linalg.norm(P0-P2,axis=1))
    n=np.clip(np.maximum(np.ceil(area/(pix*pix)*DENS),np.ceil(me/pix)*3),1,6000).astype(np.int64); idx=np.repeat(np.arange(len(Fs)),n)
    if len(idx)>40_000_000: idx=idx[np.random.default_rng(1).random(len(idx))<40_000_000/len(idx)]
    rng=np.random.default_rng(seed); u=rng.random((len(idx),1),dtype=np.float32); v=rng.random((len(idx),1),dtype=np.float32)
    fl=(u+v)>1; u=np.where(fl,1-u,u); v=np.where(fl,1-v,v); w=1-u-v
    Pt=P0[idx]*w+P1[idx]*u+P2[idx]*v; Cc=(C[Fs[idx,0]]*w+C[Fs[idx,1]]*u+C[Fs[idx,2]]*v).astype(np.uint8); Nn=nrm[idx]
    t=np.radians(az); ax=np.array([np.cos(t),np.sin(t),0],np.float32); view=np.array([-np.sin(t),np.cos(t),0],np.float32)
    e=np.radians(elev); cdir=np.cos(e)*view+np.sin(e)*np.array([0,0,1],np.float32); upv=-np.sin(e)*view+np.cos(e)*np.array([0,0,1],np.float32)
    uu=Pt@ax; dd=Pt@cdir; hh=Pt@upv
    px=((uu-cx)/pix+W/2).astype(np.int32); py=((h1-hh)/pix).astype(np.int32)
    ok=(px>=0)&(px<W)&(py>=0)&(py<H); s=np.nonzero(ok)[0]; s=s[np.argsort(-dd[s],kind='stable')]
    light=0.6*cdir+0.5*upv+0.4*ax; light/=np.linalg.norm(light)
    sh=np.clip(np.abs(Nn[s]@light),0,1)*0.85+0.15
    col=np.full((H,W,3),255,np.uint8); gry=col.copy()
    col[py[s],px[s]]=Cc[s]; gry[py[s],px[s]]=(sh[:,None]*np.array([235,232,225])).astype(np.uint8)
    return col,gry
def sheet(Y,C,F,azs,h0,h1,hw,W,out,cx=0.0,elev=0.0):
    cols=[];grys=[]
    for a in azs:
        c,g=render(Y,C,F,a,h0,h1,hw,W,cx=cx,elev=elev); cols.append(c); grys.append(g)
    Image.fromarray(np.concatenate([np.concatenate(cols,1),np.concatenate(grys,1)],0)).save(out)
