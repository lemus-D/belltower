import sys; sys.path.insert(0,'.')
import numpy as np
from rend import *
import rend; rend.DENS=3
d=np.load('cache/s4.npz'); Y,C,F=d['Y'],d['C'],d['F']
sheet(Y,C,F,[0,45],1.0,3.9,0.45,520,'look_s4_shaft.png')
