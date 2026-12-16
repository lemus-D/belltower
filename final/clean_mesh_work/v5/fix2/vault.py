"""vault.py: re-skin the teal Guastavino vault with tile courses + pale joints (plane slicing). Saves vault_soup.npz and vault_idx.npy"""
import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
import numpy as np, time
from slicelib import *
from R import load
t0=time.time()
Y,C,F=load('../fix1/final_local.npz')
P=Y[F]; cen=P.mean(1)
teal=(C[F][:,:,1]==146).all(1)&(C[F][:,:,0]==104).all(1)&(cen[:,2]>0.3)
idx=np.nonzero(teal)[0]; print('teal faces',len(idx))
Ft=F[idx]; Vc=Y.copy()
n=np.cross(P[idx][:,1]-P[idx][:,0],P[idx][:,2]-P[idx][:,0]); n/=np.linalg.norm(n,axis=1)[:,None]+1e-30
shallow=abs(n[:,2])>=0.6; sx=(~shallow)&(abs(n[:,0])>abs(n[:,1])); sy=(~shallow)&~sx
print('shallow',shallow.sum(),'steep facing x',sx.sum(),'steep facing y',sy.sum())
G=0.0006; TL=0.040; TW=0.020; ZC=0.0125
def slab_rows(Fg, axis_row, vec_row, step, lo, hi):
    for j in range(int(np.floor(lo/step)),int(np.ceil(hi/step))+1):
        for d in (-G/2,G/2):
            c=step*j+d
            if lo<c<hi:
                global Vc
                Vc,Fg=slice_plane(Vc,Fg,vec_row,c)
    return Fg
EX=np.array([1.,0,0]); EY=np.array([0,1.,0]); EZ=np.array([0,0,1.])
out=[]; meta=[]
def process(Fg, rowvec, rowcoord, colvec, colcoord, tag):
    global Vc
    # rows
    lo=Vc[Fg.ravel()]@rowvec; lo,hi=lo.min()-1e-3,lo.max()+1e-3
    Fg=slab_rows(Fg,0,rowvec,TW if tag=='s' else ZC,lo,hi)
    step=TW if tag=='s' else ZC
    Pc=Vc[Fg].mean(1); rc=Pc@rowvec; row=np.floor(rc/step).astype(np.int64)
    res=[]
    for par in (0,1):
        Fq=Fg[(row%2)==par]
        if len(Fq)==0: continue
        cc=Vc[Fq.ravel()]@colvec; clo,chi=cc.min()-1e-3,cc.max()+1e-3
        off=0.5*par*TL
        for j in range(int(np.floor((clo-off)/TL)),int(np.ceil((chi-off)/TL))+1):
            for d in (-G/2,G/2):
                c=off+TL*j+d
                if clo<c<chi: Vc,Fq=slice_plane(Vc,Fq,colvec,c)
        res.append(Fq)
    Fg=np.concatenate(res); Pc=Vc[Fg].mean(1)
    rc=Pc@rowvec; i_=np.floor(rc/step).astype(np.int64); fr=rc/step-i_
    cc=Pc@colvec; xa=cc/TL-0.5*(i_%2); mi=np.floor(xa).astype(np.int64); fa=xa-mi
    mort=(np.minimum(fr,1-fr)*step<G/2+1e-6)|(np.minimum(fa,1-fa)*TL<G/2+1e-6)
    return Fg,i_,mi,mort
allP=[];allC=[]
BASE=np.array([112.,152.,142.]); MORT=np.array([186.,200.,190.])
for name,sel,rv,cv,tg,k in [('shallow',shallow,EY,EX,'s',1),('steepx',sx,EZ,EY,'z',2),('steepy',sy,EZ,EX,'z',3)]:
    Fg=Ft[sel]
    if len(Fg)==0: continue
    Fg,i_,mi,mort=process(Fg,rv,None,cv,None,tg)
    u=[hash01(k,i_,mi,q) for q in (1,2,3)]
    col=BASE[None]*(1+0.07*(u[0]-0.5))[:,None]+np.stack([6*(u[1]-0.5),5*(u[1]-0.5),5*(u[2]-0.5)],1)
    col[mort]=MORT
    allP.append(Vc[Fg]); allC.append(np.repeat(col[:,None,:],3,1)); print(name,len(Fg),round(time.time()-t0))
np.savez('vault_soup.npz',P=np.concatenate(allP),C=np.concatenate(allC)); np.save('vault_idx.npy',idx)
print('done',round(time.time()-t0))
