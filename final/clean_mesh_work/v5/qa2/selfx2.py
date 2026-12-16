import numpy as np, json
c=np.load('selfx_-9_99.npy'); reg=json.load(open('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/regions.json'))['clocks']
cc=np.array([r['centre_local'] for r in reg])
dcl=np.min(np.linalg.norm(c[:,None,:]-cc[None],axis=2),1)
inclk=dcl<0.27
print('total',len(c),'near clocks (r<0.27 of a clock centre):',inclk.sum())
rest=c[~inclk]
zb=[(-1,0.0,'below ground z<0'),(0.0,0.8,'arcade/steps z 0-0.8'),(0.8,3.0,'shaft lower 0.8-3.0'),(3.0,3.8,'clock stage (non-clock)'),(3.8,4.45,'belfry openings 3.8-4.45'),(4.45,4.62,'belfry cornice/rail 4.45-4.62'),(4.62,9,'cupola/spire >4.62')]
for lo,hi,n in zb:
    m=(rest[:,2]>=lo)&(rest[:,2]<hi); print(' %-32s %d'%(n,m.sum()))
    if m.sum():
        cl=np.round(rest[m]/0.04).astype(int); uc,ci=np.unique(cl,axis=0,return_inverse=True); ci=ci.ravel()
        for j in np.argsort(-np.bincount(ci))[:4]: print('      cluster',(ci==j).sum(),'at',rest[m][ci==j].mean(0).round(3))
# clock rim radial dist distribution
k=np.argmin(np.linalg.norm(c[inclk][:,None,:]-cc[None],axis=2),1); 
dd=np.linalg.norm(c[inclk]-cc[k],axis=1); print('clock-near radial dist percentiles',np.percentile(dd,[0,10,50,90,100]).round(3), 'per clock',np.bincount(k))
