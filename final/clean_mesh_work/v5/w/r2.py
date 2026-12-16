import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, load, render_close as rc
Y,C,F=load.load_v4()
col,gry,dep=rc.render(Y,C,F,270,0,(0.3,0,1.25),0.45,0.35,1100)
col2,gry2,dep2=rc.render(Y,C,F,0,0,(0,0.3,1.25),0.45,0.35,1100)
rc.saveimg('r2.png',col,gry)
rc.saveimg('r2b.png',col2,gry2)
