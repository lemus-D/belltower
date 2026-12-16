import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v3')
from load import *
from meshlib import *
Y,C,F=load_v4(); nv=len(Y)
ei,ej=adjacency(F,nv)
deg=np.bincount(ei,minlength=nv).astype(np.float32)
mean=np.stack([np.bincount(ei,weights=Y[ej,k],minlength=nv) for k in range(3)],1)/np.maximum(deg,1)[:,None]
lap=np.linalg.norm(mean-Y,axis=1)
# face normals & dihedral roughness
N=face_normals(Y,F); N/= (np.linalg.norm(N,axis=1,keepdims=True)+1e-20)
print('lap pcts',np.percentile(lap,[50,90,99,99.9]))
# edge length median
el=np.linalg.norm(Y[ei]-Y[ej],axis=1); print('edge len med',np.median(el))
# normalised roughness: lap / local mean edge length
mel=np.bincount(ei,weights=el,minlength=nv)/np.maximum(deg,1); rr=lap/np.maximum(mel,1e-6)
z=Y[:,2]; cheb=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
regions={'plaza/steps z<-0.07':(z<-0.07)&(cheb>0.72),'loggia floor/ceiling-ish cheb<0.73 z<0.55':(cheb<0.73)&(z<0.55)&(cheb>0.36),
 'arcade outer face z[-0.07,0.52] cheb>0.725':(z>-0.07)&(z<0.52)&(cheb>0.725),'entablature z[.52,.69]':(z>=0.52)&(z<0.69)&(cheb>0.5),'cornice z[.69,.78]':(z>=0.69)&(z<0.78)&(cheb>0.5),
 'balustrade z[.78,.93]':(z>=0.78)&(z<0.93)&(cheb>0.5),'deck':(z>0.925)&(z<0.935)&(cheb>0.36)&(cheb<0.72),'shaft 1.0-3.7':(z>1.0)&(z<3.7),'shaft-top balustrade 3.72-3.9':(z>=3.72)&(z<3.9),
 'belfry 3.9-4.45':(z>=3.9)&(z<4.45),'belfry rail 4.45-4.545':(z>=4.45)&(z<4.545),'top >=4.545':(z>=4.545)}
for k,m in regions.items(): print('%-45s n=%7d  lap/edge p50=%.3f p90=%.3f p99=%.3f | lap mm-units p90=%.4f'%(k,m.sum(),*np.percentile(rr[m],[50,90,99]),np.percentile(lap[m],90)))
np.save('t20_lap.npy',lap)
