import sys; sys.path.insert(0,'.')
import numpy as np
from rend import *
d=np.load('cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
Fs=F[(Y[F,2].min(1)>0.45)&(Y[F,2].max(1)<2.2)]
sheet(Y,C,Fs,[45,135],-1.0,1.4,0.95,640,'look_v3_deck_oblique.png',elev=50)
Ft=F[(Y[F,2].min(1)>4.2)]
sheet(Y,C,Ft,[45,135],-2.0,1.3,0.5,640,'look_v3_top_oblique.png',elev=40)
