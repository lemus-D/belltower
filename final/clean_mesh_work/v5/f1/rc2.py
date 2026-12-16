"""Exact orthographic renderer using open3d RaycastingScene (no sampling artefacts).
render(Y,C,F,az,elev,centre,hw,hh,W,ss=1,clip=None) -> col, gry, dep   (same conventions as render_close.render)
clip: optional (axis,value,sign) cutaway: drops triangles whose centroid has sign*(p[axis]-value)>0 ."""
import numpy as np, open3d as o3d
def _basis(az,elev):
    t=np.radians(az); e=np.radians(elev)
    ax=np.array([np.cos(t),np.sin(t),0],np.float32); view=np.array([-np.sin(t),np.cos(t),0],np.float32)
    cdir=np.cos(e)*view+np.sin(e)*np.array([0,0,1],np.float32); upv=np.cross(cdir,ax); upv*= 1 if upv[2]>0 else -1
    return ax,cdir,upv
_cache={}
def scene(Y,F,key):
    if key in _cache and _cache[key][0] is Y: return _cache[key][1]
    s=o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(np.ascontiguousarray(Y,np.float32)),o3d.core.Tensor(np.ascontiguousarray(F,np.uint32)))
    _cache[key]=(Y,s); return s
def render(Y,C,F,az,elev,centre,hw,hh,W,ss=2,clip=None,key='m',flip=False,bg=255):
    if clip is not None:
        ax_,v_,sg=clip; cen=Y[F].mean(1); keep=sg*(cen[:,ax_]-v_)<=0; Fk=F[keep]; key=key+str(clip)
    else: Fk=F
    s=scene(Y,Fk,key)
    ax,cdir,upv=_basis(az,elev); centre=np.asarray(centre,np.float32)
    pix=2*hw/W; H=int(round(2*hh/pix)); Ws,Hs=W*ss,H*ss; ps=2*hw/Ws
    u=(np.arange(Ws)+0.5)*ps-hw; v=hh-(np.arange(Hs)+0.5)*ps
    U,V=np.meshgrid(u,v)
    org=centre[None,None]+U[...,None]*ax+V[...,None]*upv+cdir*30
    rays=np.concatenate([org,np.broadcast_to(-cdir,org.shape)],-1).reshape(-1,6).astype(np.float32)
    r=s.cast_rays(o3d.core.Tensor(rays))
    th=r['t_hit'].numpy().reshape(Hs,Ws); pid=r['primitive_ids'].numpy().reshape(Hs,Ws).astype(np.int64); uv=r['primitive_uvs'].numpy().reshape(Hs,Ws,2); nrm=r['primitive_normals'].numpy().reshape(Hs,Ws,3)
    hit=np.isfinite(th)
    pid0=np.where(hit,pid,0); tri=Fk[pid0]
    w1=uv[...,0:1]; w2=uv[...,1:2]; w0=1-w1-w2
    col=(C[tri[...,0]]*w0+C[tri[...,1]]*w1+C[tri[...,2]]*w2)
    light=0.65*cdir+0.55*upv-0.5*ax; light/=np.linalg.norm(light)
    ndv=nrm@cdir
    nrm=nrm*np.where(ndv<0,-1,1)[...,None]
    sh=np.clip(nrm@light,0,1)*0.65+0.12+0.23*np.clip(nrm@upv*0.5+0.5,0,1)
    gry=sh[...,None]*np.array([235,232,225])
    col=np.where(hit[...,None],col,bg); gry=np.where(hit[...,None],gry,bg)
    dep=np.where(hit,30-th,np.nan)
    def ds(a):
        a=a.reshape(H,ss,W,ss,-1).mean((1,3)); return a
    col=ds(col).astype(np.uint8); gry=ds(gry).astype(np.uint8)
    dep=dep.reshape(H,ss,W,ss)[:,0,:,0]
    if flip: col=col[:,::-1].copy(); gry=gry[:,::-1].copy(); dep=dep[:,::-1].copy()
    return col,gry,dep
def saveimg(path,*ims):
    from PIL import Image
    Image.fromarray(np.concatenate(ims,1)).save(path)
