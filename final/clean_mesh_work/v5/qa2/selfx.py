import numpy as np, pymeshlab, time, sys
d=np.load('pw.npz'); P=d['P'].astype(np.float64); G=np.load('G_clean.npy')
zlo,zhi=float(sys.argv[1]),float(sys.argv[2])
cen=P[G].mean(1)[:,2]; 
m=(cen>=zlo)&(cen<zhi); Gs=G[m]
ms=pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(vertex_matrix=P,face_matrix=Gs.astype(np.int32)))
t=time.time()
ms.apply_filter('compute_selection_by_self_intersections_per_face')
mm=ms.current_mesh(); sel=mm.face_selection_array()
fi=np.nonzero(sel)[0]; print('z',zlo,zhi,'faces',len(Gs),'self-intersecting faces',len(fi),'time',round(time.time()-t,1))
if len(fi):
    c=P[Gs[fi]].mean(1)
    cl=np.round(c/0.05).astype(int); uc,ci=np.unique(cl,axis=0,return_inverse=True); ci=ci.ravel()
    for j in np.argsort(-np.bincount(ci))[:12]:
        mk=ci==j; print('   cluster',mk.sum(),'at',c[mk].mean(0).round(3))
    np.save('selfx_%s_%s.npy'%(sys.argv[1],sys.argv[2]),c)
