import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
Y,C,F=load_v4()
# loggia interior: cut front wall (cheb>0.62 & y>0 region removed) look from front-high into the +x? simply cut away the +y outer wall strip
cen=Y[F].mean(1)
keep=~((cen[:,1]>0.60)&(cen[:,2]<0.93)&(cen[:,2]>-0.05)) & ~((cen[:,2]>0.51)&(cen[:,2]<0.93)&(np.maximum(abs(cen[:,0]),abs(cen[:,1]))<0.74))
Fc=F[keep]
c,g,d=render(Y,C,Fc,0,35,(0,0.0,0.2),0.85,0.55,1200,dens=10); saveimg('t21_loggia_cut_front_wall.png',c,g)
# belfry closeup
c,g,d=render(Y,C,F,0,0,(0,0,4.2),0.45,0.45,800); saveimg('t21_belfry.png',c,g)
# plaza corner oblique
c,g,d=render(Y,C,F,45,30,(0.7,-0.7,0.0),0.5,0.35,900); saveimg('t21_plaza_corner.png',c,g)
