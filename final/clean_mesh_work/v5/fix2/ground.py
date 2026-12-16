"""ground.py: regularise the steps/plaza surface colours (flat per class, no paver seams) + running-bond brick walk in front of each central bay."""
import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
import numpy as np, time
from slicelib import *
from R import load
Y,C,F=load('../fix1/final_local.npz')
P=Y[F]; cen=P.mean(1); ch=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
nn=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); nn/=np.linalg.norm(nn,axis=1)[:,None]+1e-30
sel=(ch>0.736)&(cen[:,2]>-0.15)&(cen[:,2]<-0.04)&(nn[:,2]>-0.5)
idx=np.nonzero(sel)[0]; print('ground faces',len(idx))
print('z levels of up faces',np.unique(np.round(cen[idx][nn[idx,2]>0.9][:,2],3),return_counts=True))
zlev={-0.145:(190,188,180),-0.127:(204,201,192),-0.11:(204,201,192),-0.092:(204,201,192),-0.075:(208,204,194),-0.045:(208,204,194)}
RISER=(170,167,158)
Vc=Y.copy(); Fg=F[idx]
# walk rectangles (tower-local): central bay flight width +-0.16, from the plaza start outwards
W=0.16
rects=[('y+',(-W,W,0.0,9)),('y-',(-W,W,-9,0.0)),('x+',(0.0,9,-W,W)),('x-',(-9,0.0,-W,W))]
for nv_,d in [(np.array([1.,0,0]),0)]:
    pass
# slice by walk edges so the walk is a clean rectangle
for pl in ():
    vec=np.array([1.,0,0]) if pl[0]=='x' else np.array([0,1.,0]); Vc,Fg=slice_plane(Vc,Fg,vec,pl[1])
P2=Vc[Fg]; c2=P2.mean(1); n2=np.cross(P2[:,1]-P2[:,0],P2[:,2]-P2[:,0]); n2/=np.linalg.norm(n2,axis=1)[:,None]+1e-30
up=n2[:,2]>0.9; ris=abs(n2[:,2])<0.5
col=np.zeros((len(Fg),3))
col[:]=RISER
for z,cc in zlev.items(): col[up&(abs(c2[:,2]-z)<0.004)]=cc
# walk region: on the plaza level (z=-0.145) in front of the central bay, outside cheb 1.0
inwalk=np.zeros(len(Fg),bool); orient=np.zeros(len(Fg),int)
plz=up&(abs(c2[:,2]+0.145)<0.004)
for o,(nm,(x0,x1,y0,y1)) in enumerate([]):
    m=plz&(c2[:,0]>x0)&(c2[:,0]<x1)&(c2[:,1]>y0)&(c2[:,1]<y1)&(np.maximum(abs(c2[:,0]),abs(c2[:,1]))>1.02)
    inwalk|=m; orient[m]=o
print('walk faces',inwalk.sum())
outP=[];outC=[]
# non-walk faces: flat
nw=~inwalk
outP.append(P2[nw]); outC.append(np.repeat(col[nw][:,None,:],3,1))
# walk: brick tiling (courses along the walk direction)
BL=0.0268; BH=0.0100; G=0.0006
BASE=np.array([150.,92.,78.]); MORT=np.array([172.,164.,152.])
for o in range(4):
    m=inwalk&(orient==o)
    if not m.any(): continue
    Fw=Fg[m]; along=np.array([0,1.,0]) if o<2 else np.array([1.,0,0]); across=np.array([1.,0,0]) if o<2 else np.array([0,1.,0])
    # rows: strips across the walk width direction measured along `across`? courses run along the walk => rows are strips of width BH across `across`
    # row coordinate = across ; joints at along-coordinate planes
    rr=Vc[Fw.ravel()]@across; lo,hi=rr.min()-1e-3,rr.max()+1e-3
    for j in range(int(np.floor(lo/BH)),int(np.ceil(hi/BH))+1):
        for d in (-G/2,G/2):
            c=BH*j+d
            if lo<c<hi: Vc,Fw=slice_plane(Vc,Fw,across,c)
    Pc=Vc[Fw].mean(1); row=np.floor((Pc@across)/BH).astype(np.int64); res=[]
    for par in (0,1):
        Fq=Fw[(row%2)==par]
        if len(Fq)==0: continue
        cc=Vc[Fq.ravel()]@along; clo,chi=cc.min()-1e-3,cc.max()+1e-3; off=0.5*par*BL
        for j in range(int(np.floor((clo-off)/BL)),int(np.ceil((chi-off)/BL))+1):
            for d in (-G/2,G/2):
                c=off+BL*j+d
                if clo<c<chi: Vc,Fq=slice_plane(Vc,Fq,along,c)
        res.append(Fq)
    Fw=np.concatenate(res); Pc=Vc[Fw].mean(1)
    rc=Pc@across; i_=np.floor(rc/BH).astype(np.int64); fr=rc/BH-i_; cc=Pc@along; xa=cc/BL-0.5*(i_%2); mi=np.floor(xa).astype(np.int64); fa=xa-mi
    mort=(np.minimum(fr,1-fr)*BH<G/2+1e-6)|(np.minimum(fa,1-fa)*BL<G/2+1e-6)
    u=[hash01(40+o,i_,mi,q) for q in (1,2,3,4)]
    cl=BASE[None]*(1+0.14*(u[0]-0.5))[:,None]+np.stack([14*(u[1]-0.5),8*(u[2]-0.5),8*(u[2]-0.5)],1); cl=np.where((u[3]<0.1)[:,None],cl*0.82,cl); cl[mort]=MORT
    # raise the walk by a hair? keep coplanar with plaza (same surface, recoloured)
    outP.append(Vc[Fw]); outC.append(np.repeat(np.clip(cl,0,255)[:,None,:],3,1))
np.savez('ground_soup.npz',P=np.concatenate(outP),C=np.concatenate(outC)); np.save('ground_idx.npy',idx)
print('ground new faces',sum(len(p) for p in outP))
