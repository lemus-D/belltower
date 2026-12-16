import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
from PIL import Image
d=np.load('../v3/cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
for z0,name in ((0.30,'a'),(0.62,'b'),(0.85,'c')):
    m=(abs(Y[:,2]-z0)<0.006); P=Y[m]; S=900; im=np.full((S,S,3),255,np.uint8)
    px=((P[:,0]+0.9)/1.8*S).astype(int); py=((0.9-P[:,1])/1.8*S).astype(int); ok=(px>=0)&(px<S)&(py>=0)&(py<S)
    im[py[ok],px[ok]]=(0,0,0)
    Image.fromarray(im).save('an2_%s.png'%name)
