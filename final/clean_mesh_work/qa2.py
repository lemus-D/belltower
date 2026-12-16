import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work"); sys.path.insert(0,"C:/Colmap/belltower_proj/recon")
import numpy as np
from qa_common import *
import tower_frame as tf
c1,u1,r1=tf.tower_frame()
cen,up,s,hlo,hhi=frame()
print('tower_frame',c1,u1,r1); print('splat frame',cen,up,s); print('angle between ups',np.degrees(np.arccos(u1@up)),'centre diff',np.linalg.norm(c1-cen))
P,C,T=read_ply('bell_tower_mesh_clean_v2.ply')
M=tf.read_fused  # not used
d=open('../../recon/dense/meshed-clean.ply','rb').read(); e=d.index(b'end_header')+11
nv=4125830
V=np.frombuffer(d,np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')]),count=nv,offset=e)
PM=np.stack([V['x'],V['y'],V['z']],1)
for name,X in (('v2',P),('M',PM)):
    h,r=tf.cyl(X,c1,u1)
    print(name,'h pct',np.percentile(h,[0,0.1,1,50,99,99.9,100]).round(3),'r max',r.max().round(3))
    # tower axis XY offset: fit mean of shaft
    sh=(h>1)&(h<3)
    print('  shaft slice mean offset from axis (h 1..3): count',sh.sum())
    bins=np.linspace(-0.2,6.4,34)
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(h>=lo)&(h<hi)
        if m.sum()>50: print('   h %.2f-%.2f n=%7d r pct10/50/90/99 %s'%(lo,hi,m.sum(),np.percentile(r[m],[10,50,90,99]).round(3)))
