import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np, lib
d=np.load('loc.npz'); Y=d['Y'].astype(np.float64);C=d['C'];F=d['F']
cen=Y[F].mean(1); ch=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
m=(cen[:,2]<0.0)&(ch>0.60)
W=2400; hw=1.2
col,g,dep=lib.view(Y,C,F[m],0,90,np.array([0,0,0.]),hw,hw,W,ss=1,aoon=False)
H=dep; pix=2*hw/W
xs=hw-(np.arange(W)+0.5)*pix; ys=(np.arange(H.shape[0])+0.5)*pix-hw
Xg,Yg=np.meshgrid(xs,ys)
chg=np.maximum(abs(Xg),abs(Yg))
print('coverage',np.isfinite(H).mean())
# radial (chebyshev) profile per side: for each side, use band |t|<0.55, bin by s=coordinate
sides={'+x':(Xg,Yg,1),'-x':(-Xg,Yg,1),'+y':(Yg,Xg,1),'-y':(-Yg,Xg,1)}
bins=np.arange(0.70,1.13,0.005)
prof={}
for n,(s,t,_) in sides.items():
    ok=(abs(t)<0.5)&np.isfinite(H)&(s>0.7)&(s<1.13)&(abs(t)<s)
    idx=np.digitize(s[ok],bins); z=H[ok]
    p=np.array([np.median(z[idx==i]) if (idx==i).sum()>20 else np.nan for i in range(1,len(bins))])
    sd=np.array([z[idx==i].std() if (idx==i).sum()>20 else np.nan for i in range(1,len(bins))])
    prof[n]=(p,sd)
print('s    '+'  '.join('%7s'%n for n in prof))
for i in range(0,len(bins)-1,2):
    print('%.3f '%bins[i]+'  '.join('%7.4f'%prof[n][0][i] if np.isfinite(prof[n][0][i]) else '    nan' for n in prof))
print('max lateral std per side',{n:round(float(np.nanmax(prof[n][1])),4) for n in prof})
# detect step edges: where profile jumps
for n in prof:
    p=prof[n][0]; j=np.nonzero(np.abs(np.diff(p))>0.006)[0]; print(n,'jumps at s=',[(round(bins[i]+0.0025,3),round(float(p[i+1]-p[i]),4)) for i in j])
