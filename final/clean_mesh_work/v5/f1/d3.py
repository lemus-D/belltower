import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5"); sys.path.insert(0,".")
import numpy as np, load, rc2, time
X,C,F=load.read_ply('../v5_step3.ply'); Y=load.to_local(X); F=F.astype(np.int64); C=C.astype(np.float32)
t=time.time()
col,gry,dep=rc2.render(Y,C,F,0,0,(0,0.7,0.5),0.8,0.5,1200,flip=True)
print(time.time()-t)
rc2.saveimg('d3_arc.png',col,gry)
