import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5")
import numpy as np, render_close as rc
d=np.load('belfry_raw.npz'); V=d['V'].astype(np.float32); F=d['F']; fid=d['fid']
pal=np.array([[170,90,80],[200,190,170],[40,40,60],[90,80,60],[150,60,50]],np.uint8)
Cf=pal[fid]
Vc=V[F].reshape(-1,3); Cc=np.repeat(Cf,3,0); Fc=np.arange(len(F)*3).reshape(-1,3)
ims=[]
for az,el,ce,hw,hh in [(0,0,(0,0.33,4.13),0.45,0.45),(40,15,(0.2,0.2,4.2),0.45,0.45)]:
    c,g,dep=rc.render(Vc,Cc,Fc,az,el,ce,hw,hh,900,dens=10); ims.append(c[:,::-1]); ims.append(g[:,::-1])
rc.saveimg('rawprev.png',np.concatenate(ims[:2],1),np.concatenate(ims[2:],1)) if False else None
from PIL import Image
Image.fromarray(np.concatenate([np.concatenate(ims[:2],1),np.concatenate(ims[2:],1)],0)).save('rawprev.png')
