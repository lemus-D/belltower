import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
from PIL import Image
d=np.load('cache/s1.npz'); Y,C,F=d['Y'],d['C'],d['F']
loops=boundary_loops(F,len(Y))
S=1400; sc=S/1.0
def top(h0,h1,fn,ids):
    img=np.full((S,S,3),255,np.uint8)
    m=(Y[:,2]>h0)&(Y[:,2]<h1)
    px=(Y[m,0]*sc+S/2).astype(int); py=(Y[m,1]*sc+S/2).astype(int)
    ok=(px>=0)&(px<S)&(py>=0)&(py<S); img[py[ok],px[ok]]=(190,190,190)
    cols=[(255,0,0),(0,160,0),(0,0,255),(255,0,255),(0,200,200),(200,120,0)]
    for k,i in enumerate(ids):
        P=Y[loops[i]]; px=(P[:,0]*sc+S/2).astype(int); py=(P[:,1]*sc+S/2).astype(int)
        for dx in (0,1):
            for dy in (0,1): img[np.clip(py+dy,0,S-1),np.clip(px+dx,0,S-1)]=cols[k%6]
    Image.fromarray(img).save(fn)
Ls=[len(l) for l in loops]
sel=[i for i,l in enumerate(loops) if 4.5<Y[l][:,2].mean()<4.8 and len(l)>100]
print(sel,[Ls[i] for i in sel])
top(4.5,4.72,'top_belfry.png',sel)
sel=[i for i,l in enumerate(loops) if 0.89<Y[l][:,2].mean()<1.0 and len(l)>100]
print(sel,[Ls[i] for i in sel]); top(0.85,1.0,'top_deck.png',sel)
