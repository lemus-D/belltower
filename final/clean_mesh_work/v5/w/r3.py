import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, load, render_close as rc
Y,C,F=load.load_v4()
ims=[]
for az,ce in [(0,(0,0.3,1.05)),(270,(0.3,0,1.05)),(180,(0,-0.3,1.05)),(90,(-0.3,0,1.05))]:
    col,gry,dep=rc.render(Y,C,F,az,0,ce,0.4,0.3,700)
    ims.append(np.concatenate([col,gry],0))
rc.saveimg('r3.png',*ims)
print(ims[0].shape)
