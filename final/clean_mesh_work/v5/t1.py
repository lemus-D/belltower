import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *
Y,C,F=load_v4()
sys.path.insert(0,W+'v3'); import rend
from PIL import Image
for az in (0,90):
    c,g=rend.render(Y,C,F,az,-0.2,5.9,1.3,700)
    Image.fromarray(np.concatenate([c,g],1)).save('t1_full_%d.png'%az)
# profile of cheb extent
cheb=np.maximum(np.abs(Y[:,0]),np.abs(Y[:,1])); z=Y[:,2]
for z0 in np.arange(-0.2,4.6,0.1):
    m=(z>=z0)&(z<z0+0.1)
    if m.sum(): print('%.1f n=%6d cheb p5=%.3f p50=%.3f p95=%.3f max=%.3f'%(z0,m.sum(),*np.percentile(cheb[m],[5,50,95]),cheb[m].max()))
