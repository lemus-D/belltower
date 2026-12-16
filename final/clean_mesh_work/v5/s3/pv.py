"""generic close-up preview: pv.py ply tag name az el cx cy cz hw hh W [dens]"""
import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5")
import numpy as np, load, render_close as rc
a=sys.argv; path,tag=a[1],a[2]
X,C,F=load.read_ply(path); Y=load.to_local(X); F=F.astype(np.int64)
i=3
while i<len(a):
    name=a[i]; az,el=float(a[i+1]),float(a[i+2]); ce=(float(a[i+3]),float(a[i+4]),float(a[i+5])); hw,hh=float(a[i+6]),float(a[i+7]); W=int(a[i+8]); dens=float(a[i+9]); i+=10
    col,gry,dep=rc.render(Y,C,F,az,el,ce,hw,hh,W,dens=dens)
    rc.saveimg("C:/Colmap/belltower_proj/final/clean_mesh_work/v5/preview_%s_%s.png"%(tag,name),col[:,::-1].copy(),gry[:,::-1].copy()); print(name)
