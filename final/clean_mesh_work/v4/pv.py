import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *; from rend import *
from PIL import Image
# usage: pv.py npz out azs h0 h1 hw W [elev] [zmax] [cx] ; faces limited to those with min z < zmax, and optional 'cheb<' limit
f,out,azs,h0,h1,hw,W=sys.argv[1:8]; elev=float(sys.argv[8]) if len(sys.argv)>8 else 0.0
zmax=float(sys.argv[9]) if len(sys.argv)>9 else 99; zmin=float(sys.argv[10]) if len(sys.argv)>10 else -99
d=np.load(f); Y,C,F=d['Y'],d['C'],d['F']
Q=Y[F]; F=F[(Q[:,:,2].max(1)<zmax)&(Q[:,:,2].min(1)>zmin)]
sheet(Y,C,F,[float(a) for a in azs.split(',')],float(h0),float(h1),float(hw),int(W),out,elev=elev)
