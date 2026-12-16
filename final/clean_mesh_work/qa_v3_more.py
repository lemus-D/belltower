import numpy as np, open3d as o3d
q=np.load('qa_v3_cache.npz'); Y=q['Y'].astype(np.float64); F=q['F'].astype(np.int64); C=q['C'].astype(float); Pm=np.load('qa_mvsY.npy')
for z0 in np.arange(4.5,5.9,0.1):
    s=(Y[:,2]>=z0)&(Y[:,2]<z0+0.1); t=(Pm[:,2]>=z0)&(Pm[:,2]<z0+0.1)
    r=np.hypot(Y[s,0],Y[s,1]); rm=np.hypot(Pm[t,0],Pm[t,1])
    print('z %.1f v3 n=%d rmax %.3f rmed %.3f | mvs n=%d rmax %.3f rmed %.3f'%(z0,s.sum(),r.max() if s.any() else 0,np.median(r) if s.any() else 0,t.sum(),rm.max() if t.any() else 0,np.median(rm) if t.any() else 0))
lum=C.mean(1); dk=lum<20
print('dark verts',dk.sum(),'z hist',np.histogram(Y[dk,2],bins=[-1,0,0.5,0.93,1.5,4,4.6,6])[0])
r=np.hypot(Y[:,0],Y[:,1]); print('dark in arcade interior(z<0.93,r<0.65):',(dk&(Y[:,2]<0.93)&(r<0.65)).sum())
tp=Y[:,2]>4.6; print('top region colours distinct:',len(np.unique(C[tp].astype(int),axis=0)),'of',tp.sum(),'verts')
def si(lo,hi):
    Q=Y[F]; sel=(Q[:,:,2].min(1)>=lo)&(Q[:,:,2].max(1)<hi); Fb=F[sel]; u=np.unique(Fb); rm=-np.ones(len(Y),np.int64); rm[u]=np.arange(len(u))
    m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Y[u]),o3d.utility.Vector3iVector(rm[Fb])); p=m.get_self_intersecting_triangles(); 
    return len(p),len(Fb), (np.asarray(m.vertices)[np.asarray(m.triangles)[np.unique(np.asarray(p))].reshape(-1)].mean(0).round(3) if len(p) else None)
for lo,hi in ((0,0.5),(0.5,0.95),(0.95,1.8),(1.8,2.8),(2.8,3.8),(3.8,4.6),(4.55,5.2),(5.0,6.0)):
    print('selfint z %.2f..%.2f'%(lo,hi),si(lo,hi),flush=True)
