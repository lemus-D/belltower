import sys, numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter
V='C:/Colmap/belltower_proj/splat/results/tower3/views_train/'
c=np.load(V+'cameras.npz'); K=c['K']; c2w=c['c2w']
centre=c['centre']; up=c['up']; rad=float(c['rad']); h_lo=float(c['h_lo']); h_hi=float(c['h_hi']); M=c['norm_to_colmap']
T=h_hi-h_lo; S=3; DISC=0.02
P_all=[];N_all=[];C_all=[]
for i in range(len(c2w)):
    d=np.load(V+f'depth_{i:04d}.npy').astype(np.float32)
    a=np.array(Image.open(V+f'alpha_{i:04d}.png')); a=a if a.ndim==2 else a[...,0]
    H,W=d.shape
    if a.shape!=d.shape: print('shape mismatch',i,a.shape,d.shape)
    d[a<128]=0
    # discontinuity: relative range in 3x3 over valid pixels
    big=np.where(d>0,d,np.nan)
    mx=maximum_filter(np.nan_to_num(d,nan=0),3); mn=minimum_filter(np.where(d>0,d,1e9),3)
    ok=(d>0)&((mx-mn)<DISC*d)
    ok[:1]=ok[-1:]=False; ok[:,:1]=ok[:,-1:]=False
    Ki=K[i]; fx,fy,cx,cy=Ki[0,0],Ki[1,1],Ki[0,2],Ki[1,2]
    u=np.arange(W,dtype=np.float32); v=np.arange(H,dtype=np.float32)
    X=(u[None,:]-cx)/fx*d; Y=(v[:,None]-cy)/fy*d
    P=np.stack([X,Y,d],-1)
    dx=np.zeros_like(P); dy=np.zeros_like(P)
    dx[:,1:-1]=P[:,2:]-P[:,:-2]; dy[1:-1]=P[2:]-P[:-2]
    n=np.cross(dx,dy)
    # subsample
    sel=np.zeros_like(ok); sel[1::S,1::S]=True; m=ok&sel
    Pm=P[m]; nm=n[m]
    nn=np.linalg.norm(nm,axis=1); nm=nm/np.maximum(nn,1e-12)[:,None]
    flip=(nm*Pm).sum(1)>0; nm[flip]*=-1
    ray=Pm/np.linalg.norm(Pm,axis=1)[:,None]
    good=(nn>0)&((-(nm*ray).sum(1))>0.15)
    Pm=Pm[good]; nm=nm[good]
    rgb=np.array(Image.open(V+f'rgb_{i:04d}.png').convert('RGB'))[m][good]
    R=c2w[i][:3,:3]; t=c2w[i][:3,3]
    Pw=(R@Pm.T).T+t; Nw=(R@nm.T).T
    Q=Pw-centre; h=Q@up; rr=np.linalg.norm(Q-np.outer(h,up),axis=1)
    k=(rr<=0.7*rad)&(h>=h_lo-0.05*T)&(h<=h_hi+0.03*T)
    P_all.append(Pw[k].astype(np.float32)); N_all.append(Nw[k].astype(np.float32)); C_all.append(rgb[k])
    if i%50==0: print(i,k.sum(),flush=True)
P=np.concatenate(P_all);N=np.concatenate(N_all);C=np.concatenate(C_all)
print('total',len(P))
np.savez('fuseB_splatpts.npz',P=P,N=N,C=C)
