"""pv2.py ply tag name az el cx cy cz hw hh W [clipaxis clipval clipsign]  (repeat groups of 9 or 12 args)"""
import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5"); sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/f1")
import numpy as np, load, rc2
a=sys.argv; path,tag=a[1],a[2]
X,C,F=load.read_ply(path); Y=load.to_local(X); F=F.astype(np.int64); C=C.astype(np.float32)
i=3
while i<len(a):
    name=a[i]; az,el=float(a[i+1]),float(a[i+2]); ce=(float(a[i+3]),float(a[i+4]),float(a[i+5])); hw,hh=float(a[i+6]),float(a[i+7]); W=int(a[i+8]); i+=9
    clip=None
    if i<len(a) and a[i]=='clip': clip=(int(a[i+1]),float(a[i+2]),int(a[i+3])); i+=4
    col,gry,dep=rc2.render(Y,C,F,az,el,ce,hw,hh,W,clip=clip,flip=True)
    rc2.saveimg("C:/Colmap/belltower_proj/final/clean_mesh_work/v5/f1/pv_%s_%s.png"%(tag,name),col,gry); print(name)
