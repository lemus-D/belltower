import sys; sys.path.insert(0,'.')
import numpy as np
from rend import *
import rend
d=np.load('cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
sheet(Y,C,F,[0,90,180,270],-0.2,6.1,0.8,380,'look_v3_full.png')
sheet(Y,C,F,[0,45],2.6,4.7,0.45,560,'look_v3_belfry_clock.png')
