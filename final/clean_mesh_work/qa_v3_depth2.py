import sys; sys.path.insert(0,'v3'); sys.path.insert(0,'.')
import numpy as np, open3d as o3d
from common2 import *
R,ce2=frame()
D='../../splat/results/tower3/views_train/'
d=np.load(D+'cameras.npz'); T=d['norm_to_colmap']; S=np.linalg.norm(T[:3,0]); Rn=T[:3,:3]/S
# splat tip/base in mesh frame
ce=d['centre'];up=d['up']
for nm,h in (('h_lo',d['h_lo']),('h_hi',d['h_hi'])):
    p=T@np.append(ce+up*h,1); print(nm,'-> mesh-frame z',((p[:3]-ce2)@R.T)[2].round(4),'xy',((p[:3]-ce2)@R.T)[:2].round(3))
q=np.load('qa_v3_cache.npz'); Y=q['Y'].astype(np.float64); F=q['F']
Pm=np.load('qa_mvsY.npy').astype(np.float64)
m=o3d.io.read_triangle_mesh('../../recon/dense/meshed-clean.ply'); Fm=np.asarray(m.triangles)
def scene(V,Fc):
    s=o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.core.Tensor(V.astype(np.float32)),o3d.core.Tensor(Fc.astype(np.uint32))); return s
sV=scene(Y,F); sM=scene(Pm,Fm)
names=d['names']; N=len(names)
vid=[i for i in range(N) if str(names[i]).startswith('IMG_') or 'IMG' in str(names[i])]
print('names sample',names[:3],names[-3:],'n video-like',len(vid))
sel=np.arange(0,N,6)
acc={'v3':[], 'mvs':[]}; recs=[]
for i in sel:
    dep=np.load(D+'depth_%04d.npy'%i) if False else np.load(D+'depth_%s.npy'%(str(i).zfill(4)))
    H,W=dep.shape; s=4; ys,xs=np.mgrid[s//2:H:s,s//2:W:s]; z=dep[ys,xs]; K=d['K'][i]*1.0
    # K corresponds to image size d['W'][i],d['H'][i]; depth may be same
    sx=W/d['W'][i]; sy=H/d['H'][i]; fx,fy,cx,cy=K[0,0]*sx,K[1,1]*sy,K[0,2]*sx,K[1,2]*sy
    ok=z>0
    xc=(xs-cx)/fx*z; yc=(ys-cy)/fy*z; pc=np.stack([xc,yc,z],-1)
    c2w=d['c2w'][i]; pw=pc@c2w[:3,:3].T+c2w[:3,3]; pcol=(pw@T[:3,:3].T+T[:3,3]); pm=(pcol-ce2)@R.T
    rad=np.linalg.norm(pm[...,:2],axis=-1)
    zz=pm[...,2]; lim=np.where(zz<0.95,0.80,np.where(zz<4.55,0.52,np.where(zz<5.0,0.45,0.35))); ok&=(rad<lim)&(zz>0.05)&(zz<6.3)
    if ok.sum()<500: continue
    # rays in colmap world
    Cw=(T@np.append(c2w[:3,3],1))[:3]; Rw=Rn@c2w[:3,:3]
    dirc=np.stack([(xs-cx)/fx,(ys-cy)/fy,np.ones_like(z)],-1); dirw=dirc@Rw.T
    org=(Cw-ce2)@R.T; dirm=dirw@R.T; ln=np.linalg.norm(dirm,axis=-1,keepdims=True)
    rays=np.concatenate([np.broadcast_to(org,dirm.shape),dirm/ln],-1)[ok].astype(np.float32)
    zsplat=z[ok]*S
    for nm,sc in (('v3',sV),('mvs',sM)):
        t=sc.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy(); zm=t/ln[ok][:,0]  # z-depth
        hit=np.isfinite(zm); diff=np.where(hit,zm-zsplat,np.nan)
        acc[nm].append((diff,pm[ok],np.full(ok.sum(),i)))
    
H0=5.855
for nm in acc:
    diff=np.concatenate([a[0] for a in acc[nm]]); pm=np.concatenate([a[1] for a in acc[nm]]); vi=np.concatenate([a[2] for a in acc[nm]])
    np.savez('qa_depth_%s.npz'%nm,diff=diff.astype(np.float32),pm=pm.astype(np.float32),vi=vi)
    hit=np.isfinite(diff); print('==',nm,'pixels',len(diff),'mesh miss frac',(~hit).mean().round(4),'(ray passes through / no surface where splat has surface)')
    az=np.degrees(np.arctan2(pm[:,1],pm[:,0]))%360
    for lo,hi in ((0,0.5),(0.5,0.85),(0.85,1.3),(1.3,2.2),(2.2,3.0),(3.0,3.8),(3.8,4.2),(4.2,4.6),(4.6,5.0),(5.0,5.4),(5.4,5.9)):
        s=(pm[:,2]>=lo)&(pm[:,2]<hi); 
        if s.sum()<300: continue
        dd=diff[s]; h=np.isfinite(dd); a=np.abs(dd[h])
        r=a[a<0.3]; 
        print('  z %.2f..%.2f n=%6d miss=%.3f median signed=%+.4f (mesh-splat; +=mesh farther) |d|med=%.4f >1%%H=%.3f >3%%H=%.3f'%(lo,hi,s.sum(),1-h.mean(),np.median(dd[h]),np.median(a),(a>0.01*H0).mean(),(a>0.03*H0).mean()),' | within0.3: frac=%.3f med|d|=%.4f >1%%H=%.3f'%(len(r)/max(1,len(a)),np.median(r) if len(r) else np.nan,(r>0.01*H0).mean() if len(r) else np.nan))
