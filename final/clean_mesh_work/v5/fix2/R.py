import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np, lib
from PIL import Image
D='C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2/'
def load(p):
    d=np.load(p); return d['V'].astype(np.float64),d['C'],d['F'].astype(np.int64)
def go(Y,C,F,name,az,el,c,hw,hh,W=800,ss=1,out=D+'pv/'):
    col,g,d=lib.view(Y,C,F,az,el,c,hw,hh,W,ss=ss)
    import os; os.makedirs(out,exist_ok=True)
    Image.fromarray(np.concatenate([col,g],1)).save(out+name+'.png'); return col
if __name__=='__main__':
    Y,C,F=load(sys.argv[1]); tag=sys.argv[2]; o=D+'pv_'+tag+'/'
    go(Y,C,F,'clock',0,0,(0,0.36,3.36),0.3,0.3,600,out=o)
    go(Y,C,F,'arc_front',0,3,(0,0,0.35),0.85,0.6,700,out=o)
    go(Y,C,F,'arc_corner',45,15,(0.3,0.3,0.3),0.9,0.7,700,out=o)
    go(Y,C,F,'below',20,-40,(0,0,0.2),0.9,0.7,600,out=o)
    go(Y,C,F,'steps',30,25,(0.5,0.5,-0.1),0.7,0.4,700,out=o)
    go(Y,C,F,'belfry',30,15,(0,0,4.3),0.5,0.5,600,out=o)
    go(Y,C,F,'full',35,20,(0,0,2.3),1.6,2.8,450,out=o)
