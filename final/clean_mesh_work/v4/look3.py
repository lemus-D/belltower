import sys; sys.path.insert(0,'.')
import numpy as np
from PIL import Image, ImageDraw
from meshlib import *
d=np.load('cache/s2.npz'); Y,C,F=d['Y'],d['C'],d['F']
l=np.load('cache/outer_loop.npy'); P=Y[l]
print(len(l),'cheb',np.maximum(abs(P[:,0]),abs(P[:,1])).min(),np.maximum(abs(P[:,0]),abs(P[:,1])).max())
im=Image.new('RGB',(800,800),'white'); dr=ImageDraw.Draw(im)
s=1000
pts=[(400+x*s,400-y*s) for x,y,z in P]; dr.line(pts+[pts[0]],fill=(255,0,0),width=1)
# vertices of M in the z band 4.40-4.55 as dots
m=(Y[:,2]>4.46)&(Y[:,2]<4.545)
for x,y,z in Y[m][::7]: dr.point((400+x*s,400-y*s),fill=(0,0,255))
im.save('look_loop.png')
