import sys; sys.path.insert(0,'.')
import numpy as np
from rend import *
d=np.load('../v2/cache/s2.npz'); Y,C,F=d['Y'],d['C'],d['F']
sheet(Y,C,F,[0,45],3.7,6.3,0.5,620,'look_upper_v2s2.png')
