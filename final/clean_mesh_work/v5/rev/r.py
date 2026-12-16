import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np
from load import read_ply,to_local
from render_close import render,saveimg
X,C,F=read_ply('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/bell_tower_mesh_clean_v5_fix1.ply')
Y=to_local(X)
print(Y.min(0),Y.max(0),len(F))
O='C:/Colmap/belltower_proj/final/clean_mesh_work/v5/rev/'
def go(name,az,el,c,hw,hh,W=900):
    col,g,d=render(Y,C,F,az,el,c,hw,hh,W); saveimg(O+name+'.png',col,g)
go('full45',45,30,(0,0,2.3),1.6,2.8,500)
go('arc_corner',45,15,(0.3,0.3,0.3),0.9,0.7,700)
go('arc_front',0,5,(0,0,0.35),0.85,0.6,800)
go('below',20,-40,(0,0,0.2),0.9,0.7,700)
go('steps',30,25,(0.5,0.5,-0.1),0.7,0.4,700)
go('clock',0,0,(0,0.35,3.36),0.3,0.3,700)
go('clock2',90,0,(0.35,0,3.36),0.3,0.3,700)
go('win',0,10,(0,0.35,2.2),0.3,0.5,600)
go('weld',45,20,(0,0,4.55),0.5,0.4,700)
go('top_below',30,-25,(0,0,0.5),0.8,0.5,700)
