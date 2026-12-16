import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
Y,C,F=load_v4(); z=Y[:,2]
cheb=np.maximum(np.abs(Y[:,0]),np.abs(Y[:,1]))
m0=(np.abs(Y[:,0])>0.5)|(np.abs(Y[:,1])>0.5)
print('outer profile (p98 of cheb for verts with outer position)')
for z0 in np.arange(0.40,1.00,0.01):
    m=(z>=z0)&(z<z0+0.01)&(cheb>0.36)&(cheb<0.9)
    if m.sum()>20: print('z=%.2f n=%5d cheb p50=%.3f p98=%.3f'%(z0,m.sum(),np.median(cheb[m]),np.percentile(cheb[m],98)))
# top-down heights of deck
up=(Y[F,2]>0.45).all(1)&(Y[F,2]<1.0).all(1); Fu=F[up]
c,g,d=render(Y,C,Fu,0,90,(0,0,0.5),0.9,0.9,1000,dens=8)
hgt=d+0.5
j,i=np.mgrid[0:1000,0:1000]; pix=1.8/1000; x=-0.9+(i+.5)*pix; y=-(-0.9+(j+.5)*pix); ch=np.maximum(abs(x),abs(y))
m=(ch>0.36)&(ch<0.74)&np.isfinite(hgt)
hh_,e=np.histogram(hgt[m],bins=np.arange(0.4,1.0,0.01))
print('deck-top heights hist'); [print('  %.2f %d'%(e[k],v)) for k,v in enumerate(hh_) if v>500]
saveimg('t16_deck.png',c,g)
