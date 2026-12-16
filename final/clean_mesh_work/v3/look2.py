import sys; sys.path.insert(0,'.')
import numpy as np
from rend import *
d=np.load('cache/s2.npz'); Y,C,F=d['Y'],d['C'],d['F']
sheet(Y,C,F,[0,45],-0.1,1.5,0.95,700,'look_s2_arcade.png')
sheet(Y,C,F,[0,45],3.5,4.75,0.45,700,'look_s2_belfry.png')
