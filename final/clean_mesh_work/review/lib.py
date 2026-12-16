import sys,numpy as np
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v2')
from common2 import *
R,ce2=frame()
def load():
    X,C,F=read_mesh('C:/Colmap/belltower_proj/final/clean_mesh_work/bell_tower_mesh_clean_v2.ply')
    Y=((X.astype(np.float64)-ce2)@R.T).astype(np.float32)
    return Y,C,F
def render(Y,C,F,cam,tgt,fov_deg,W,H,out,sel_mask=None,dens=2.0,shade=True,maxpts=40_000_000):
    from PIL import Image
    cam=np.array(cam,np.float32);tgt=np.array(tgt,np.float32)
    f=(tgt-cam);f/=np.linalg.norm(f); r=np.cross(f,[0,0,1]);
    if np.linalg.norm(r)<1e-3: r=np.array([1,0,0],np.float32)
    r=r/np.linalg.norm(r); u=np.cross(r,f)
    foc=0.5*W/np.tan(np.radians(fov_deg)/2)
    Fs=F if sel_mask is None else F[sel_mask[F].all(1)]
    P0,P1,P2=Y[Fs[:,0]],Y[Fs[:,1]],Y[Fs[:,2]]
    cen=(P0+P1+P2)/3; d=np.linalg.norm(cen-cam,axis=1)
    nrm=np.cross(P1-P0,P2-P0); area=np.linalg.norm(nrm,axis=1)/2; nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-20
    pixsz=d/foc  # world size of a pixel at that distance
    n=np.clip(np.ceil(area/(pixsz**2)*dens),1,4000).astype(np.int64)
    tot=n.sum(); keepf=1.0
    idx=np.repeat(np.arange(len(Fs)),n)
    if len(idx)>maxpts: idx=idx[np.random.rand(len(idx))<maxpts/len(idx)]
    a_=np.random.rand(len(idx),1).astype(np.float32);b_=np.random.rand(len(idx),1).astype(np.float32)
    fl=(a_+b_)>1;a_=np.where(fl,1-a_,a_);b_=np.where(fl,1-b_,b_);w=1-a_-b_
    Pt=P0[idx]*w+P1[idx]*a_+P2[idx]*b_
    Cc=(C[Fs[idx,0]]*w+C[Fs[idx,1]]*a_+C[Fs[idx,2]]*b_).astype(np.uint8); Nn=nrm[idx]
    q=Pt-cam; z=q@f; ok=z>0.01
    q=q[ok];z=z[ok];Cc=Cc[ok];Nn=Nn[ok]
    px=(q@r/z*foc+W/2).astype(np.int32); py=(H/2-q@u/z*foc).astype(np.int32)
    ok=(px>=0)&(px<W)&(py>=0)&(py<H)
    px,py,z,Cc,Nn=px[ok],py[ok],z[ok],Cc[ok],Nn[ok]
    o=np.argsort(-z,kind='stable'); px,py,z,Cc,Nn=px[o],py[o],z[o],Cc[o],Nn[o]
    vdir=-(q[ok][o]/z[:,None]) if False else None
    col=np.full((H,W,3),255,np.uint8);gry=col.copy()
    col[py,px]=Cc
    L=np.array([0.4,-0.5,0.8],np.float32);L/=np.linalg.norm(L)
    sh=np.clip(np.abs(Nn@L),0,1)*0.8+0.2
    gry[py,px]=(sh[:,None]*np.array([235,232,225])).astype(np.uint8)
    img=np.concatenate([col,gry],1)
    Image.fromarray(img).save(out); print('saved',out,flush=True)
