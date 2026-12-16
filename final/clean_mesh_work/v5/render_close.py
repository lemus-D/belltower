"""v5 close-up ortho renderer (tower-local frame, z up). Triangle-sampled z-buffer.
render(Y,C,F,az,elev,centre(3),hw,hh,W) -> colour, shaded, depth(view-distance; nan where empty), in screen layout.
 az: camera sits on the (-sin az, cos az,0) side (az=0 -> looks at +y face from +y; az=90 -> +x? see FACE_AZ); elev in degrees.
 centre: world point at screen centre; hw,hh half extents (units); W pixel width.
Also saveimg()/sheet() helpers. Depth = coordinate along the camera direction (larger = nearer to camera)."""
import numpy as np
from PIL import Image
FACE_AZ={(1,1):0,(0,-1):90,(1,-1):180,(0,1):270}   # (axis,sign) -> az so the camera looks at that face from outside
def render(Y,C,F,az,elev,centre,hw,hh,W,dens=10,seed=0,maxs=30_000_000):
    pix=2*hw/W; H=int(2*hh/pix); centre=np.asarray(centre,np.float32)
    t=np.radians(az); e=np.radians(elev)
    ax=np.array([np.cos(t),np.sin(t),0],np.float32); view=np.array([-np.sin(t),np.cos(t),0],np.float32)
    cdir=np.cos(e)*view+np.sin(e)*np.array([0,0,1],np.float32); upv=np.cross(cdir,ax); upv*= 1 if upv[2]>0 else -1
    # bbox cull
    P=Y-centre
    uu_v=P@ax; hh_v=P@upv
    vin=(np.abs(uu_v)<hw+0.1)&(np.abs(hh_v)<hh+0.1)
    sel=np.nonzero(vin[F].any(1))[0]; Fs=F[sel]
    P0,P1,P2=Y[Fs[:,0]],Y[Fs[:,1]],Y[Fs[:,2]]
    nrm=np.cross(P1-P0,P2-P0); area=np.linalg.norm(nrm,axis=1)/2; nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-20
    me=np.maximum(np.maximum(np.linalg.norm(P1-P0,axis=1),np.linalg.norm(P2-P1,axis=1)),np.linalg.norm(P0-P2,axis=1))
    n=np.clip(np.maximum(np.ceil(area/(pix*pix)*dens),np.ceil(me/pix)*3),1,8000).astype(np.int64); idx=np.repeat(np.arange(len(Fs)),n)
    if len(idx)>maxs: idx=idx[np.random.default_rng(1).random(len(idx))<maxs/len(idx)]
    rng=np.random.default_rng(seed); u=rng.random((len(idx),1),dtype=np.float32); v=rng.random((len(idx),1),dtype=np.float32)
    fl=(u+v)>1; u=np.where(fl,1-u,u); v=np.where(fl,1-v,v); w=1-u-v
    Pt=P0[idx]*w+P1[idx]*u+P2[idx]*v-centre; Cc=(C[Fs[idx,0]]*w+C[Fs[idx,1]]*u+C[Fs[idx,2]]*v).astype(np.uint8); Nn=nrm[idx]
    uu=Pt@ax; dd=Pt@cdir; hh_=Pt@upv
    px=((uu+hw)/pix).astype(np.int32); py=((hh-hh_)/pix).astype(np.int32)
    ok=(px>=0)&(px<W)&(py>=0)&(py<H); s=np.nonzero(ok)[0]; s=s[np.argsort(dd[s],kind='stable')]   # near last
    light=0.6*cdir+0.5*upv+0.4*ax; light/=np.linalg.norm(light)
    sh=np.clip(np.abs(Nn[s]@light),0,1)*0.85+0.15
    col=np.full((H,W,3),255,np.uint8); gry=col.copy(); dep=np.full((H,W),np.nan,np.float32)
    col[py[s],px[s]]=Cc[s]; gry[py[s],px[s]]=(sh[:,None]*np.array([235,232,225])).astype(np.uint8); dep[py[s],px[s]]=dd[s]
    return col,gry,dep
def saveimg(path,*ims):
    Image.fromarray(np.concatenate(ims,1)).save(path)
