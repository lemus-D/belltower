import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
Y,C,F=load_v4()
c,g,d=render(Y,C,F,0,0,(0,0,0.45),1.1,0.65,1100,dens=10); saveimg('t10_arc_front.png',c); saveimg('t10_arc_front_sh.png',g)
c,g,d=render(Y,C,F,0,25,(0,0,0.2),1.2,0.9,900); saveimg('t10_arc_obl.png',c,g)
c,g,d=render(Y,C,F,45,20,(0,0,0.3),1.3,0.9,900); saveimg('t10_arc_corner.png',c,g)
