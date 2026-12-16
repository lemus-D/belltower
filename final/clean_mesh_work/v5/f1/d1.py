import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5")
import numpy as np, load, render_close as rc
X,C,F=load.read_ply('../v5_step3.ply'); Y=load.to_local(X); F=F.astype(np.int64)
print(len(Y),len(F), Y.min(0),Y.max(0))
# region arcade front +y: take pilaster at x~0.27, z 0.2..0.5
col,gry,dep=rc.render(Y,C,F,0,0,(0.27,0.7,0.35),0.12,0.12,600,dens=30)
rc.saveimg('d1_pil.png',col[:,::-1],gry[:,::-1])
d=dep[~np.isnan(dep)]; print('depth uniq range',np.percentile(d,[0,1,5,50,95,99,100]))
