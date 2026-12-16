import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
d=np.load('../v3/cache/s5.npz'); Y,C,F=d['Y'],d['C'],d['F']
print(len(Y),len(F),Y.min(0),Y.max(0))
# facade plane of arcade, +x face
m=(Y[:,2]>0.1)&(Y[:,2]<0.8)&(abs(Y[:,1])<0.3)&(Y[:,0]>0.3)
print(np.percentile(Y[m,0],[1,5,25,50,75,95,99]))
h,e=np.histogram(Y[m,0],bins=40,range=(0.3,0.9)); print(list(zip(e[:-1].round(3),h)))
m=(Y[:,2]>0.1)&(Y[:,2]<0.8)&(Y[:,0]>-0.9)&(Y[:,0]<0.9)&(Y[:,1]>0.5)
print('xmax',Y[(Y[:,2]>0.1)&(Y[:,2]<0.8),0].max(), Y[(Y[:,2]>0.1)&(Y[:,2]<0.8),1].max())
