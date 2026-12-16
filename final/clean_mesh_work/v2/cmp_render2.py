"""usage: python -P -E cmp_render.py <label> <ply>  -> cmp_out/<label>_<region>_<view>.png (colour over lambert-shaded)
Triangle-sampled orthographic renderer: every selected triangle is sampled with ~2 points per output pixel (z-buffer),
so holes in a mesh show as holes and noise shows as noise."""
import sys, json, os, time
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work')
from cmp_common import *
from PIL import Image, ImageDraw
label, ply = sys.argv[1], sys.argv[2]
OUT='C:/Colmap/belltower_proj/final/clean_mesh_work/cmp_out/'
ce,up,rad=tower_frame(); up=up.astype(np.float32); ce=ce.astype(np.float32)
a=np.cross(up,[1,0,0]); a/=np.linalg.norm(a); b=np.cross(up,a); a=a.astype(np.float32); b=b.astype(np.float32)
J=json.load(open(OUT+'theta.json')); th=J['t0']; ce=np.array(J['ce2'],np.float32)
# regions: name -> (h0,h1,halfwidth) in COLMAP units about the axis
REG={'1_plaza':(-0.25,0.5,1.6,900),'2_arcade':(-0.1,1.15,0.9,640),'3_shaft':(1.0,2.6,0.45,420),'4_clocks':(2.7,3.95,0.45,480),
     '5_belfry':(3.55,4.85,0.45,480),'6_cupola':(4.55,5.5,0.4,560),'7_spire':(5.15,6.3,0.4,480)}
t0=time.time()
X,C,F=read_mesh(ply); print(label,len(X),len(F),'loaded',time.time()-t0,flush=True)
Q=X-ce; h=Q@up; ua=Q@a; ub=Q@b; r=np.hypot(ua,ub)
for rn,(h0,h1,hw,W) in REG.items():
    vm=(h>h0-0.05)&(h<h1+0.05)&(r<hw*1.6)
    fm=vm[F].all(1); fi=np.nonzero(fm)[0]
    Fs=F[fi]; print(rn,'tris',len(fi),flush=True)
    H=int(W*(h1-h0)/(2*hw)); pix=2*hw/W
    for vn,t in (('face',th),('corner',th+np.pi/4)):
        img=np.full((H*2,W,3),255,np.uint8)
        if len(fi):
            ax=(np.cos(t)*a+np.sin(t)*b).astype(np.float32); view=np.cross(up,ax).astype(np.float32)
            P0,P1,P2=X[Fs[:,0]],X[Fs[:,1]],X[Fs[:,2]]
            nrm=np.cross(P1-P0,P2-P0); area=np.linalg.norm(nrm,axis=1)/2
            nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-20
            n=np.clip(np.ceil(area/(pix*pix)*2),1,6000).astype(np.int64)
            n=np.minimum(n,6000)
            idx=np.repeat(np.arange(len(Fs)),n); tot=len(idx); 
            if tot>30_000_000:
                keep=np.random.rand(tot)<30_000_000/tot; idx=idx[keep]
            u=np.random.rand(len(idx),1).astype(np.float32); v=np.random.rand(len(idx),1).astype(np.float32)
            fl=(u+v)>1; u=np.where(fl,1-u,u); v=np.where(fl,1-v,v); w=1-u-v
            Pt=P0[idx]*w+P1[idx]*u+P2[idx]*v
            Cc=(C[Fs[idx,0]]*w+C[Fs[idx,1]]*u+C[Fs[idx,2]]*v).astype(np.uint8)
            Nn=nrm[idx]; del P0,P1,P2
            Qp=Pt-ce; uu=Qp@ax; dd=Qp@view; hh=Qp@up
            px=((uu/pix)+W/2).astype(np.int32); py=((h1-hh)/pix).astype(np.int32)
            ok=(px>=0)&(px<W)&(py>=0)&(py<H)
            sel=np.nonzero(ok)[0]; sel=sel[np.argsort(-dd[sel],kind='stable')]
            light=(0.5*(-view)+0.55*up+0.45*ax).astype(np.float32); light/=np.linalg.norm(light)
            sh=np.clip(np.abs(Nn[sel]@light),0,1)*0.85+0.15
            img[py[sel],px[sel]]=Cc[sel]
            img[H+py[sel],px[sel]]=(sh[:,None]*np.array([235,232,225])).astype(np.uint8)
        Image.fromarray(img).save(f'{OUT}{label}_{rn}_{vn}.png')
print(label,'done',time.time()-t0)
