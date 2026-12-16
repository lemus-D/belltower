"""vault2.py: loggia-interior clean-up. (1) smooth the jagged teal/brick/stone label boundaries (majority filter on the face-adjacency graph),
(2) tile the vault with Guastavino-style tile courses + pale joints, (3) re-skin curved brick (arch reveals) with running bond.
Saves loggia_soup.npz (new faces, tower-local) and loggia_idx.npy (faces of final_local removed)."""
import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
import numpy as np, time
from slicelib import *
from R import load
t0=time.time()
Y,C,F=load('../fix1/final_local.npz')
P=Y[F]; cen=P.mean(1); Cv=C[F].astype(float); Cm=Cv.mean(1)
nn=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); ar=np.linalg.norm(nn,axis=1)/2; nn/=np.linalg.norm(nn,axis=1)[:,None]+1e-30
ch=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
flat=np.abs(nn).max(1)>0.99999
isteal=(Cv[:,:,1]==146).all(1)&(Cv[:,:,0]==104).all(1)&(cen[:,2]>0.3)
warm=((Cv[:,:,0]-Cv[:,:,2])>25).all(1)&(Cm[:,0]<200)
region=(cen[:,2]>0.34)&(cen[:,2]<0.56)&(ch>0.34)&(ch<0.74)
isbrickc=warm&~flat&(cen[:,2]>-0.05)&(cen[:,2]<0.56)&(ch>0.34)&(ch<0.73)
# label: 1 teal, 2 curved brick, 0 other
lab=np.zeros(len(F),np.int8); lab[isbrickc]=2; lab[isteal]=1
# mixed-colour faces (gradient 'teeth') inside the zone: give them a single class by vertex majority
vt=(Cv[:,:,1]==146)&(Cv[:,:,0]==104); vw=((Cv[:,:,0]-Cv[:,:,2])>25)&(Cv[:,:,0]<200)
uni=(Cv[:,0]==Cv[:,1]).all(1)&(Cv[:,1]==Cv[:,2]).all(1)
zone0=(cen[:,2]>0.34)&(cen[:,2]<0.56)&(ch>0.34)&(ch<0.74)
mixed=zone0&~uni&(vt.any(1)|(vw.any(1)&~flat))
nt=vt.sum(1); nw=vw.sum(1)
lab[mixed&(nt>=2)]=1
lab[mixed&(nt<2)&(nw>=2)&~flat]=2
# faces of mixed class 0: flat colour = mean of their non-teal vertex colours
m0=mixed&(lab==0)
fixc={}
Cflat=Cm.copy()
nonteal=(~vt)[:,:,None]*Cv; cnt_nt=np.maximum((~vt).sum(1),1)[:,None]
Cflat[m0]=(nonteal.sum(1)/cnt_nt)[m0]
print('mixed faces',mixed.sum(),'-> teal',(mixed&(lab==1)).sum(),'brick',(mixed&(lab==2)).sum(),'other',m0.sum())
# dual adjacency via position-welded vertex ids
pk=np.rint(Y/1e-6).astype(np.int64); _,pid=np.unique(pk,axis=0,return_inverse=True); pid=pid.ravel()
Fp=pid[F]; e=np.concatenate([Fp[:,[0,1]],Fp[:,[1,2]],Fp[:,[2,0]]]); fo=np.tile(np.arange(len(F)),3)
es=np.sort(e,1); k=es[:,0]*(pid.max()+1)+es[:,1]; o=np.argsort(k,kind='stable'); ks=k[o]; fs=fo[o]
same=ks[1:]==ks[:-1]; a=fs[:-1][same]; b=fs[1:][same]
print('adj pairs',len(a))
# only faces within the candidate zone participate (teal/curved-brick/neighbours in region)
zone=region|isteal|isbrickc
nb=[[] for _ in range(0)]
A=np.concatenate([a,b]); B=np.concatenate([b,a])
m=zone[A]&zone[B]; A=A[m]; B=B[m]
newlab=lab.copy()
for it in range(4):
    cnt=np.zeros((len(F),3),np.int32)
    for L in (0,1,2): np.add.at(cnt[:,L],A,(newlab[B]==L).astype(np.int32))
    deg=cnt.sum(1)
    best=cnt.argmax(1); bc=cnt.max(1)
    cur=newlab; flip=zone&(best!=cur)&(bc>=2)&(cnt[np.arange(len(F)),cur]<=1)&(deg>=2)
    # only flips among teal <-> others (and brick<->others) in the vault region; don't turn stone/other into teal unless adjacent majority says
    newlab=np.where(flip,best,cur).astype(np.int8)
    print('iter',it,'flipped',flip.sum(),' teal',(newlab==1).sum(),' brickc',(newlab==2).sum())
changed=np.nonzero((newlab!=lab)|m0)[0]; print('changed faces',len(changed))
# colour for faces that changed to non-teal: mean colour of majority neighbours; for -> teal use teal
fc=Cflat.copy()
needcol=changed[(newlab[changed]!=1)&(newlab[changed]!=lab[changed])]
if len(needcol):
    # neighbour colour average (neighbours with the new label in the same lab as target)
    acc=np.zeros((len(F),3)); nc=np.zeros(len(F))
    ok=(newlab[B]==newlab[A])&(lab[B]==newlab[A])
    np.add.at(acc,A[ok],Cm[B[ok]]); np.add.at(nc,A[ok],1)
    got=nc[needcol]>0; fc[needcol[got]]=acc[needcol[got]]/nc[needcol[got]][:,None]
    # others: keep colour
tealset=np.nonzero(newlab==1)[0]
bset=np.nonzero(newlab==2)[0]
print('teal',len(tealset),'curved brick',len(bset))
# faces whose class stays 'other' but changed from teal/brick (flipped out) -> pass through with flat colour fc
fl_out=changed[newlab[changed]==0]
# ---- tiling
Vc=Y.copy(); G=0.0006
EX=np.array([1.,0,0]); EY=np.array([0,1.,0]); EZ=np.array([0,0,1.])
def tile(Fg, TL, TWd, ZC, G, tag):
    """returns Fg, rowidx, colidx, mortar flag, group id   (shallow: plan grid; steep: z courses)"""
    global Vc
    nl=np.cross(Vc[Fg[:,1]]-Vc[Fg[:,0]],Vc[Fg[:,2]]-Vc[Fg[:,0]]); nl/=np.linalg.norm(nl,axis=1)[:,None]+1e-30
    shallow=abs(nl[:,2])>=0.6; sx=(~shallow)&(abs(nl[:,0])>abs(nl[:,1])); sy=(~shallow)&~sx
    outs=[]
    for gid,(sel,rv,cv,step) in enumerate([(shallow,EY,EX,TWd),(sx,EZ,EY,ZC),(sy,EZ,EX,ZC)]):
        Fgg=Fg[sel]
        if len(Fgg)==0: continue
        rr=Vc[Fgg.ravel()]@rv; lo,hi=rr.min()-1e-3,rr.max()+1e-3
        for j in range(int(np.floor(lo/step)),int(np.ceil(hi/step))+1):
            for d in (-G/2,G/2):
                c=step*j+d
                if lo<c<hi: Vc,Fgg=slice_plane(Vc,Fgg,rv,c)
        Pc=Vc[Fgg].mean(1); row=np.floor((Pc@rv)/step).astype(np.int64); res=[]
        for par in (0,1):
            Fq=Fgg[(row%2)==par]
            if len(Fq)==0: continue
            cc=Vc[Fq.ravel()]@cv; clo,chi=cc.min()-1e-3,cc.max()+1e-3; off=0.5*par*TL
            for j in range(int(np.floor((clo-off)/TL)),int(np.ceil((chi-off)/TL))+1):
                for d in (-G/2,G/2):
                    c=off+TL*j+d
                    if clo<c<chi: Vc,Fq=slice_plane(Vc,Fq,cv,c)
            res.append(Fq)
        Fgg=np.concatenate(res); Pc=Vc[Fgg].mean(1)
        rc=Pc@rv; i_=np.floor(rc/step).astype(np.int64); fr=rc/step-i_
        cc=Pc@cv; xa=cc/TL-0.5*(i_%2); mi=np.floor(xa).astype(np.int64); fa=xa-mi
        mort=(np.minimum(fr,1-fr)*step<G/2+1e-6)|(np.minimum(fa,1-fa)*TL<G/2+1e-6)
        outs.append((Fgg,i_,mi,mort,np.full(len(Fgg),gid)))
    return [np.concatenate([o_[q] for o_ in outs]) for q in range(5)]
allP=[];allC=[]
# teal vault
Fg,i_,mi,mort,gid=tile(F[tealset],0.040,0.020,0.0125,G,'v')
u=[hash01(1+gid,i_,mi,q) for q in (1,2,3)]
BASE=np.array([112.,152.,142.]); MORT=np.array([186.,200.,190.])
col=BASE[None]*(1+0.07*(u[0]-0.5))[:,None]+np.stack([6*(u[1]-0.5),5*(u[1]-0.5),5*(u[2]-0.5)],1); col[mort]=MORT
allP.append(Vc[Fg]); allC.append(np.repeat(col[:,None,:],3,1)); print('teal tiled',len(Fg),round(time.time()-t0))
# curved brick
Fg,i_,mi,mort,gid=tile(F[bset],0.0268,0.0100,0.0100,G,'b')
u=[hash01(11+gid,i_,mi,q) for q in (1,2,3,4)]
BB=np.array([132.,106.,102.]); MB=np.array([178.,170.,160.])
col=BB[None]*(1+0.16*(u[0]-0.5))[:,None]+np.stack([22*(u[1]-0.5),12*(u[2]-0.5),12*(u[2]-0.5)],1)
col=np.where((u[3]<0.10)[:,None],col*0.8,col); col[mort]=MB
allP.append(Vc[Fg]); allC.append(np.repeat(np.clip(col,0,255)[:,None,:],3,1)); print('brick tiled',len(Fg),round(time.time()-t0))
# flipped-out faces keep their geometry with the flat colour of the surrounding class
if len(fl_out): allP.append(Y[F[fl_out]]); allC.append(np.repeat(np.clip(fc[fl_out],0,255)[:,None,:],3,1))
idx=np.unique(np.concatenate([tealset,bset,fl_out]))
np.savez('loggia_soup.npz',P=np.concatenate(allP),C=np.concatenate(allC)); np.save('loggia_idx.npy',idx)
print('done faces removed',len(idx),'new',sum(len(p) for p in allP),round(time.time()-t0))
