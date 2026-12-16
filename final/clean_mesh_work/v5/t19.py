import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
Y,C,F=load_v4()
f1=F[(Y[F,2]<0.50).all(1)]
c,g,d=render(Y,C,f1,0,90,(0,0,0.2),0.85,0.85,1000,dens=8); saveimg('t19_plan_low.png',c,g)
f2=F[(Y[F,2]>-0.02).all(1)&(Y[F,2]<0.93).all(1)&(np.maximum(abs(Y[F,0]),abs(Y[F,1])).min(1)<0.8)]
c,g,d=render(Y,C,f2,0,-90,(0,0,0.3),0.85,0.85,1000,dens=8); saveimg('t19_underside.png',c,g)
