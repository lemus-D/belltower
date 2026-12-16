import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *; from rend import *
from PIL import Image
d=np.load('../v3/cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
Q=Y[F]; cen=Q.mean(1); cheb=np.maximum(abs(cen[:,0]),abs(cen[:,1]))
fr=(cheb>0.375)&(cheb<0.63)&(cen[:,2]>-0.2)&(cen[:,2]<0.95)
print('free-space faces',fr.sum())
h,e=np.histogram(cen[fr,2],bins=24,range=(-0.2,0.95)); print(list(zip(e[:-1].round(2),h)))
Ff=F[fr]
c1,g1=render(Y,C,Ff,0,-0.2,1.0,0.9,900); c2,g2=render(Y,C,Ff,30,-0.2,1.0,0.9,900,elev=-60)
c3,g3=render(Y,C,Ff,0,-0.2,1.0,0.9,900,elev=89)
Image.fromarray(np.concatenate([np.concatenate([c1,c2,c3],1),np.concatenate([g1,g2,g3],1)],0)).resize((1500,int(1500*2*c1.shape[0]/(3*900)))).save('an7.png')
