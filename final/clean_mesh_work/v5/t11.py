import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *
from PIL import Image
Y,C,F=load_v4()
# section images: slab in t, plot (s along +x? use axis 0: s=x, t=y) ; y-axis=z
def section(t0,dt,ax,out,s_rng=(-1.15,1.15),z_rng=(-0.2,1.1),scale=500):
    t=Y[:,1-ax]; m=np.abs(t-t0)<dt
    s=Y[m,ax]; z=Y[m,2]; col=C[m]
    W_=int((s_rng[1]-s_rng[0])*scale); H=int((z_rng[1]-z_rng[0])*scale)
    img=np.full((H,W_,3),255,np.uint8)
    px=((s-s_rng[0])*scale).astype(int); py=((z_rng[1]-z)*scale).astype(int); ok=(px>=0)&(px<W_)&(py>=0)&(py<H)
    img[py[ok],px[ok]]=col[ok]; Image.fromarray(img).save(out); return img
section(0.0,0.004,1,'t11_sec_y0.png')   # slab y~0 -> plot x vs z  (cut through the x-axis bays)
section(0.48,0.004,1,'t11_sec_y48.png')
section(0.0,0.004,0,'t11_sec_x0.png')
