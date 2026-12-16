import numpy as np
from scipy.ndimage import median_filter, binary_dilation
from PIL import Image
R='C:/Colmap/belltower_proj/splat/results/tower3/views_train/'
c=np.load(R+'cameras.npz');centre=c['centre'];up=c['up'];hlo=float(c['h_lo']);T=float(c['h_hi']-c['h_lo']);rad=float(c['rad'])
pf=np.load('profile.npz')
bins=np.linspace(-0.05,1.03,11)
tot=np.zeros(10);aft=np.zeros(10);crop=np.zeros(10)
for i in range(0,491,12):
    d=np.load(R+f'depth_{i:04d}.npy').astype(np.float32);Ki=c['K'][i];H,W=d.shape
    v,u=np.mgrid[0:H,0:W];dd=d.copy()
    med=median_filter(d,size=3);disc=np.abs(d-med)>0.02*np.maximum(d,1e-6)
    p=np.stack([(u-Ki[0,2])/Ki[0,0]*d,(v-Ki[1,2])/Ki[1,1]*d,d],-1).reshape(-1,3)
    pw=p@c['c2w'][i][:3,:3].T+c['c2w'][i][:3,3];Q=pw-centre;h=Q@up;rr=np.linalg.norm(Q-np.outer(h,up),axis=1)
    inn=(rr<=np.interp(h,pf['h'],pf['cap']))&(h>hlo-0.05*T)&(h<hlo+1.03*T)
    hb=(h-hlo)/T
    ok=inn&~binary_dilation(disc.reshape(-1).reshape(H,W)|~inn.reshape(H,W),iterations=2).reshape(-1)
    tot+=np.histogram(hb[inn],bins)[0];aft+=np.histogram(hb[ok],bins)[0]
print(np.round(bins[:-1],2));print(tot.astype(int));print(aft.astype(int));print(np.round(aft/np.maximum(tot,1),2))
