import sys; sys.path.insert(0,'v3'); sys.path.insert(0,'.')
import numpy as np, open3d as o3d, json
from common2 import *
R,ce2=frame()
d=np.load('../../splat/results/tower3/views_train/cameras.npz'); S=np.linalg.norm(d['norm_to_colmap'][:3,0]); print('splat->colmap scale',S,'splat height',d['h_hi']-d['h_lo'],'=> colmap units',(d['h_hi']-d['h_lo'])*S)
q=np.load('qa_v3_cache.npz'); Y=q['Y'].astype(np.float64); F=q['F']
print('v3 tip z',Y[:,2].max(),'floor',Y.min(0)[2])
# MVS mesh
m=o3d.io.read_triangle_mesh('../../recon/dense/meshed-clean.ply'); P=np.asarray(m.vertices); print('mvs verts',len(P),'faces',len(m.triangles))
Pm=(P-ce2)@R.T; print('mvs bbox',Pm.min(0).round(3),Pm.max(0).round(3))
np.save('qa_mvsY.npy',Pm.astype(np.float32))
Fm=np.asarray(m.triangles)
def scene(V,Fc):
    s=o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.core.Tensor(V.astype(np.float32)),o3d.core.Tensor(Fc.astype(np.uint32))); return s
sM=scene(Pm,Fm); sV=scene(Y,F)
def dist(s,pts):
    out=[]; 
    for i in range(0,len(pts),500000): out.append(s.compute_distance(o3d.core.Tensor(pts[i:i+500000].astype(np.float32))).numpy())
    return np.concatenate(out)
rng=np.random.default_rng(0)
# sample v3 surface points (vertices) and MVS verts subset
d_v2m=dist(sM,Y); idx=rng.choice(len(Pm),1500000,replace=False); d_m2v=dist(sV,Pm[idx]); Pms=Pm[idx]
np.savez('qa_cmp.npz',d_v2m=d_v2m.astype(np.float32),d_m2v=d_m2v.astype(np.float32),idx=idx)
H=Y[:,2].max()-0.0  # nominal; use tip-minus-floor
Ht=Y[:,2].max()-0.0
print('H (tip above z=0)',Ht,'1%% of H = %.4f'%(0.01*Ht))
th=0.01*Ht
for nm,dd in (('v3->mvs',d_v2m),('mvs->v3',d_m2v)):
    print(nm,'pct 50/90/95/99/99.9',np.percentile(dd,[50,90,95,99,99.9]).round(4),' frac>1%H',(dd>th).mean().round(4))
# bin by z and azimuth
def report(pts,dd,tag):
    z=pts[:,2]; az=np.degrees(np.arctan2(pts[:,1],pts[:,0]))%360
    print('==',tag,'by z band: n, median, frac>1%H, frac>3%H')
    for lo,hi in ((-0.2,0),(0,0.5),(0.5,0.85),(0.85,1.3),(1.3,2.2),(2.2,3.0),(3.0,3.8),(3.8,4.2),(4.2,4.6),(4.6,5.0),(5.0,5.4),(5.4,5.9)):
        s=(z>=lo)&(z<hi)
        if s.sum()>50: print('  z %.2f..%.2f n=%7d med=%.4f >1%%=%.3f >3%%=%.3f p95=%.3f'%(lo,hi,s.sum(),np.median(dd[s]),(dd[s]>th).mean(),(dd[s]>3*th).mean(),np.percentile(dd[s],95)))
    # worst cells
    zb=np.digitize(z,np.arange(-0.2,6.0,0.4)); ab=(az//30).astype(int)
    cells=[]
    for zi in np.unique(zb):
        for ai in range(12):
            s=(zb==zi)&(ab==ai)
            if s.sum()>200: cells.append(((dd[s]>th).mean(),s.sum(),np.arange(-0.2,6.0,0.4)[zi-1],ai*30,np.median(dd[s])))
    cells.sort(reverse=True); print('  worst z/az cells (frac>1%H, n, z0, az0, med):'); 
    for c in cells[:12]: print('   %.2f n=%d z0=%.1f az=%d-%d med=%.4f'%(c[0],c[1],c[2],c[3],c[3]+30,c[4]))
report(Y,d_v2m,'v3 verts vs mvs'); report(Pms,d_m2v,'mvs verts vs v3')
