import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2')
from R import *
Y,C,F=lib.load_ply_local('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/bell_tower_mesh_clean_v5_fix2.ply')
O='C:/Colmap/belltower_proj/final/clean_mesh_work/v5/'
def g(n,*a,**k): go(Y,C,F,n,*a,out=O,**k)
g('preview_v5_fix2_full_az30',30,18,(0,0,2.3),1.6,2.8,600)
g('preview_v5_fix2_full_az120',120,18,(0,0,2.3),1.6,2.8,600)
for i,(az,c) in enumerate([(0,(0,0.34,3.37)),(90,(0.34,0,3.37)),(180,(0,-0.34,3.37)),(270,(-0.34,0,3.37))]):
    g('preview_v5_fix2_clock%d'%i,az,0,c,0.3,0.3,700)
g('preview_v5_fix2_arcade_front',0,3,(0,0,0.35),0.85,0.6,800)
g('preview_v5_fix2_arcade_corner',45,15,(0.3,0.3,0.3),0.9,0.7,800)
g('preview_v5_fix2_steps',30,25,(0.5,0.5,-0.1),0.7,0.4,800)
g('preview_v5_fix2_belfry',30,15,(0,0,4.3),0.5,0.5,700)
g('preview_v5_fix2_openings',0,8,(0,0.35,2.2),0.3,0.5,600)
g('preview_v5_fix2_arch_closeup',15,-12,(0.484,0.74,0.40),0.16,0.14,900)
zc=Y[F][:,:,2].max(1); F2=F[zc>0.3]
go(Y,C,F2,'preview_v5_fix2_vault_below',0,-85,(0,0,0.4),0.85,0.85,1000,out=O)
g('preview_v5_fix2_underside',20,-40,(0,0,0.2),0.9,0.7,600)
g('preview_v5_fix2_top',30,10,(0,0,5.2),0.45,0.8,500)
