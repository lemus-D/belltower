import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *
from PIL import Image
Y,C,F=load_v4(); z=Y[:,2]
FACES=[(0,1),(0,-1),(1,1),(1,-1)]
res=0.004
for ax,sg in FACES:
    t=Y[:,1-ax]; s=Y[:,ax]*sg
    m=(np.abs(t)<0.36)&(z>0.9)&(z<3.9)&(s>0.15)
    gi=((t[m]+0.36)/res).astype(int); gj=((3.9-z[m])/res).astype(int)
    H=int(3.0/res)+1; Wd=int(0.72/res)+1
    g=np.full((H,Wd),-1.0); np.maximum.at(g,(gj,gi),s[m])
    print(ax,sg,'shaft plane median',np.median(s[m&(s>0.3)]), 'p5,p95',np.percentile(s[m&(s>0.3)],[5,95]))
    img=np.zeros((H,Wd,3),np.uint8); d=np.clip((0.35-g)/0.04,0,1)
    img[...]=(255*(1-d))[...,None].astype(np.uint8); img[g<0]=(255,0,255)
    Image.fromarray(img).save('t3_depth_%d_%d.png'%(ax,sg))
