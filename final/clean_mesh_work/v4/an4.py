import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
from PIL import Image
d=np.load('../v3/cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
ZB=4.545
used=(Y[F,2]<ZB-1e-6).any(1)
print('faces total',len(F),'lower',used.sum())
Cf=C.astype(np.float32); lum=Cf@np.array([0.3,0.55,0.15],np.float32)
res=0.002; 
for ax,sg in ((0,1),(0,-1),(1,1),(1,-1)):
    t=1-ax
    m=(Y[:,2]>3.7)&(Y[:,2]<4.6)&(np.abs(Y[:,ax]*sg-0.345)<0.08)&(np.abs(Y[:,t])<0.40)
    P=Y[m]; L=lum[m]
    # dark map
    W_=int(0.8/res); H_=int(0.9/res)
    im=np.full((H_,W_,3),255,np.uint8)
    px=((P[:,t]+0.4)/res).astype(int); py=((4.6-P[:,2])/res).astype(int)
    dep=(P[:,ax]*sg-0.345)
    # colour by depth
    g=np.clip(128+dep*2500,0,255).astype(np.uint8)
    im[py,px]=np.c_[g,g,g]
    im2=np.full((H_,W_,3),255,np.uint8); im2[py,px]=np.c_[np.clip(L,0,255),np.clip(L,0,255),np.clip(L,0,255)].astype(np.uint8)
    Image.fromarray(np.concatenate([im,im2],1)).save('an4_%d%d.png'%(ax,sg>0))
