import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5")
import numpy as np, load, render_close as rc
from PIL import Image
X,C,F=load.read_ply('../v5_step3.ply'); Y=load.to_local(X); F=F.astype(np.int64)
ims=[]
for az in (0,90,180,270):
    col,gry,dep=rc.render(Y,C,F,az,0,(0,0,3.0),1.0,3.45,520,dens=8)
    ims.append(np.concatenate([col[:,::-1],gry[:,::-1]],0))
rc.saveimg('../preview_v5_step3_tri4.png',*ims)
a=[Image.open('../preview_v5_step3_clock_%s.png'%n).crop((0,0,900,900)).resize((450,450)) for n in ('py','nx','ny','px')]
W=Image.new('RGB',(1800,450)); [W.paste(x,(i*450,0)) for i,x in enumerate(a)]; W.save('../preview_v5_step3_clocks4.png')
print('done')
