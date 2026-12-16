import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *
Y,C,F=load_v4(); z=Y[:,2]; cheb=np.maximum(np.abs(Y[:,0]),np.abs(Y[:,1]))
for z0 in np.arange(3.60,4.70,0.02):
    m=(z>=z0)&(z<z0+0.02)&(cheb>0.2)&(cheb<0.5)
    if m.sum()>20: print('z=%.2f n=%5d cheb p50=%.3f p98=%.3f max=%.3f'%(z0,m.sum(),np.median(cheb[m]),np.percentile(cheb[m],98),cheb[m].max()))
print('top verts z>=4.545:',(z>=4.545).sum(), 'min z of cap ring?')
m=(z>4.50)&(z<4.60)&(cheb<0.35); 
import collections
print(np.histogram(z[(z>4.4)&(z<4.7)],bins=np.arange(4.4,4.7,0.01)))
