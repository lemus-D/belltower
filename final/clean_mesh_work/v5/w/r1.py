import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, load, render_close as rc
Y,C,F=load.load_v4()
col,gry,dep=rc.render(Y,C,F,0,0,(0,0.5,0.3),0.8,0.45,1800)
rc.saveimg('w/r1.png',col)
