import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5")
import numpy as np, render_close as rc
from PIL import Image
d=np.load(sys.argv[1]); P=d['P'].reshape(-1,3).astype(np.float32); C=np.clip(d['C'].reshape(-1,3),0,255).astype(np.uint8); F=np.arange(len(P)).reshape(-1,3)
views=eval(sys.argv[3]); ims=[]
for az,el,ce,hw,hh in views:
    c,g,dep=rc.render(P,C,F,az,el,ce,hw,hh,900,dens=30); ims.append(np.concatenate([c[:,::-1],g[:,::-1]],1))
Image.fromarray(np.concatenate(ims,0)).save(sys.argv[2])
