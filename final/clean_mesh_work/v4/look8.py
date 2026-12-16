import sys; sys.path.insert(0,'.')
import numpy as np
from rend import *
d=np.load('cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
Fs=F[(Y[F,2].min(1)>0.8)&(Y[F,2].max(1)<1.3)]
print(len(Fs))
sheet(Y,C,Fs,[90],-1.0,1.0,0.85,800,'look_v3_deck_top.png',elev=89)
