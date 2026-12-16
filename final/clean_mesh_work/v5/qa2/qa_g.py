import numpy as np
d=np.load('pw.npz'); P=d['P']; G=np.load('G_clean.npy'); nv=len(P)
a=P[G]; cr=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]); ar=np.linalg.norm(cr,axis=1)/2; n=cr/np.maximum(np.linalg.norm(cr,axis=1,keepdims=True),1e-30); cen=a.mean(1)
rad=np.hypot(cen[:,0],cen[:,1]); dot=(n[:,0]*cen[:,0]+n[:,1]*cen[:,1])/np.maximum(rad,1e-9)
m=(cen[:,2]>4.9)&(cen[:,2]<5.6)&(rad>0.02)&(np.abs(n[:,2])<0.9)
print('spire/cone faces',m.sum(),'outward(by area %)',round(100*ar[m&(dot>0)].sum()/ar[m].sum(),2))
m=(np.abs(cen[:,2]+0.145)<0.002)&(n[:,2]!=0); print('plaza top z=-0.145 faces',m.sum(),'up-facing %',round(100*(n[m,2]>0).mean(),2))
m=(np.abs(cen[:,2]+0.17)<0.002); print('z=-0.17 slab faces',m.sum(),'down-facing %',round(100*(n[m,2]<0).mean(),2),'bbox',P[G[m]].reshape(-1,3).min(0).round(2),P[G[m]].reshape(-1,3).max(0).round(2))
m=(np.abs(cen[:,2]+0.0575)<0.002)|(np.abs(cen[:,2]+0.06)<0.003); print('arcade floor faces',m.sum(),'up %',round(100*(n[m,2]>0).mean(),1))
# vault: teal faces: use no colours here; faces with z 0.37..0.51 & |nz|>0.9 
m=(cen[:,2]>0.36)&(cen[:,2]<0.52)&(np.abs(n[:,2])>0.9)&(np.maximum(abs(cen[:,0]),abs(cen[:,1]))<0.72)&(np.maximum(abs(cen[:,0]),abs(cen[:,1]))>0.36); print('vault/ceiling-ish faces',m.sum(),'down-facing area %',round(100*ar[m&(n[:,2]<0)].sum()/ar[m].sum(),1))
# orientation conflicts by group
e=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]); dk=e[:,0]*nv+e[:,1]; ud,dc=np.unique(dk,return_counts=True); bad=ud[dc>1]; be=np.stack([bad//nv,bad%nv],1); mid=(P[be[:,0]]+P[be[:,1]])/2
ch=np.maximum(abs(mid[:,0]),abs(mid[:,1]))
print('orientation-conflict edges',len(bad),': outer0.729',(abs(ch-0.729)<0.01).sum(),' inner0.348',(abs(ch-0.348)<0.01).sum(),' belfry z>3.8',(mid[:,2]>3.8).sum(),' other',len(bad)-(abs(ch-0.729)<0.01).sum()-(abs(ch-0.348)<0.01).sum()-(mid[:,2]>3.8).sum())
# duplicate faces (same vertex triple)
fs=np.sort(G,1); u,c=np.unique(fs,axis=0,return_counts=True); print('duplicate faces',(c>1).sum())
# opposite-facing coincident faces (internal)  
# bbox extremes of main
print('total surface area',ar.sum().round(3))
