import numpy as np
q=np.load('qa_v3_cache.npz'); Y=q['Y'].astype(np.float64)
Pm=np.load('qa_mvsY.npy').astype(np.float64)
def prof(P,tag):
    print('==',tag)
    for z0 in np.arange(-0.2,6.2,0.2):
        s=(P[:,2]>=z0)&(P[:,2]<z0+0.2)
        if s.sum()<30: continue
        x=P[s,0];y=P[s,1]; r=np.hypot(x,y)
        # extent along x and y axes (tower-aligned?), and rotated 45
        print('z %.1f n=%6d  x[%.3f,%.3f] y[%.3f,%.3f]  rmax=%.3f r_p95=%.3f'%(z0,s.sum(),x.min(),x.max(),y.min(),y.max(),r.max(),np.percentile(r,95)))
prof(Y,'v3'); prof(Pm[::4],'mvs')
