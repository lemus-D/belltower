import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
d=np.load('cache/s6e.npz'); Y,C,F=d['Y'],d['C'],d['F']
ch=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
for z0 in (0.80,0.85,0.90,0.925,0.93):
    mm=(abs(Y[:,2]-z0)<0.004)&(ch>0.5)&(ch<1.0); 
    if mm.sum()==0: print(z0,'none'); continue
    hh,e=np.histogram(ch[mm],bins=30,range=(0.5,0.95)); print(z0,mm.sum(),[(round(a,3),int(b)) for a,b in zip(e[:-1],hh) if b>0])
# per-face outer extent of the top rim
for ax,sg in ((0,1),(0,-1),(1,1),(1,-1)):
    t=1-ax; mm=(Y[:,2]>0.9)&(Y[:,2]<0.935)&(abs(Y[:,t])<0.6)&(Y[:,ax]*sg>0.6)
    print(ax,sg,np.percentile(Y[mm,ax]*sg,[1,10,50,90,99]).round(3))
