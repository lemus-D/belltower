import sys; sys.path.insert(0,'.')
import numpy as np
from rend import *
d=np.load('cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
sheet(Y,C,F,[0,45],4.3,6.0,0.42,640,'look_v3_top.png')
sheet(Y,C,F,[0,90,180,270],-0.2,6.1,0.62,420,'look_v3_full.png')
