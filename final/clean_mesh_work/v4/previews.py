import sys; sys.path.insert(0,'.')
import numpy as np
from PIL import Image
from common2 import *
from rend import *
W_='C:/Colmap/belltower_proj/final/clean_mesh_work/'
ply=W_+'bell_tower_mesh_clean_v3.ply'
R,ce2=frame(); X,C,F=read_mesh(ply); Y=((X.astype(np.float64)-ce2)@R.T).astype(np.float32); print('read',len(Y),len(F),flush=True)
sheet(Y,C,F,[0,90,180,270],-0.2,6.1,0.8,420,W_+'preview_v3_full.png')
sheet(Y,C,F,[45,135,225,315],-0.2,6.1,0.8,420,W_+'preview_v3_full_corner.png')
sheet(Y,C,F,[0,45],4.3,6.0,0.42,640,W_+'preview_v3_closeup_spire_cupola.png')
sheet(Y,C,F,[0,45],2.6,4.7,0.45,560,W_+'preview_v3_closeup_belfry_clocks.png')
sheet(Y,C,F,[0,45],-0.15,1.5,0.9,640,W_+'preview_v3_closeup_arcade.png')
sheet(Y,C,F,[0,45],2.9,3.8,0.40,700,W_+'preview_v3_closeup_clock.png')
Fs=F[(Y[F,2].min(1)>0.8)&(Y[F,2].max(1)<1.3)]
sheet(Y,C,Fs,[90],-1.0,1.0,0.85,800,W_+'preview_v3_deck_top.png',elev=89)
Ft=F[(Y[F,2].min(1)>4.4)]
sheet(Y,C,Ft,[90],-1.0,1.0,0.5,800,W_+'preview_v3_cupola_top.png',elev=89)
print('done')
