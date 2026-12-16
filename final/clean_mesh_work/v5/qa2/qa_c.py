import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
d=np.load('pw.npz'); P=d['P'];G=d['G']
nv=len(P)
a=P[G]; cr=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]); ar=0.5*np.linalg.norm(cr,axis=1)
deg=(G[:,0]==G[:,1])|(G[:,1]==G[:,2])|(G[:,0]==G[:,2]); G=G[~deg]; a=P[G]; cr=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]); ar=0.5*np.linalg.norm(cr,axis=1)
e=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]); es=np.sort(e,1); k=es[:,0]*nv+es[:,1]
uk,iv,cnt=np.unique(k,return_inverse=True,return_counts=True)
# nonmanifold edges location
nm=np.nonzero(cnt>2)[0]; ue=np.stack([uk//nv,uk%nv],1)
mid=(P[ue[nm,0]]+P[ue[nm,1]])/2
print('NM edges',len(nm)); 
# cluster by rounding
from scipy.cluster.vq import kmeans2
cl=np.round(mid/0.05).astype(int); uc,ci=np.unique(cl,axis=0,return_inverse=True)
for j in np.argsort(-np.bincount(ci.ravel()))[:15]: 
    m=ci.ravel()==j; print('  NM cluster',m.sum(),'at',mid[m].mean(0).round(3))
# nm vertices: vertices whose incident faces split into >1 fan
# build vertex-face fans using edge-connectivity
fo=np.tile(np.arange(len(G)),3)
# fan count per vertex: union-find over faces sharing manifold edges (cnt==2) around vertex -> approx count components per vertex of face graph restricted
two=cnt[iv]==2
# pair faces across 2-edges
order=np.argsort(iv,kind='stable'); ivs=iv[order]; fos=fo[order]
isTwo=cnt[ivs]==2
idx=np.nonzero(isTwo)[0]; f1=fos[idx[0::2]]; f2=fos[idx[1::2]]
# edges for each pair: vertex ends
ev=es[order][idx[0::2]]
# for each (vertex v, face) node; link faces f1,f2 at both endpoints
nodes_v=np.concatenate([ev[:,0],ev[:,1]]); nodes_f1=np.concatenate([f1,f1]); nodes_f2=np.concatenate([f2,f2])
# vertex-face incidence nodes
vf=np.stack([G.ravel(),np.repeat(np.arange(len(G)),3)],1)
vk=vf[:,0]*len(G)+vf[:,1]; uvk,vi=np.unique(vk,return_inverse=True)
def nid(v,f): return np.searchsorted(uvk,v*len(G)+f)
A=sp.coo_matrix((np.ones(len(nodes_v)),(nid(nodes_v,nodes_f1),nid(nodes_v,nodes_f2))),shape=(len(uvk),)*2)
n,l=connected_components(A,directed=False)
vv=uvk//len(G); 
fans=np.bincount(vv[np.unique(l,return_index=True)[1]],minlength=nv)  # components per vertex
nmv=np.nonzero(fans>1)[0]; print('non-manifold (pinch) vertices (fans>1):',len(nmv))
bvs=np.unique(es[cnt[iv]==1]); 
# pinch vertices which are not on boundary
print('  of which on boundary edges:',np.isin(nmv,bvs).sum())
cl=np.round(P[nmv]/0.05).astype(int); uc,ci=np.unique(cl,axis=0,return_inverse=True)
for j in np.argsort(-np.bincount(ci.ravel()))[:12]:
    m=ci.ravel()==j; print('  pinch cluster',m.sum(),'at',P[nmv][m].mean(0).round(3))
# orientation consistency: directed edges duplicates
dk=e[:,0]*nv+e[:,1]; ud,dc=np.unique(dk,return_counts=True); bad=ud[dc>1]
be=np.stack([bad//nv,bad%nv],1); mid=(P[be[:,0]]+P[be[:,1]])/2
print('directed dup edges',len(bad)); 
cl=np.round(mid/0.05).astype(int); uc,ci=np.unique(cl,axis=0,return_inverse=True)
for j in np.argsort(-np.bincount(ci.ravel()))[:10]:
    m=ci.ravel()==j; print('  orient-conflict cluster',m.sum(),'at',mid[m].mean(0).round(3))
# in 2-manifold edges: how many have conflicting orientation (both faces same direction)
e2=e[iv>=0]
# signed volume per component
A2=sp.coo_matrix((np.ones(len(G)),(G[:,0],G[:,1])),shape=(nv,nv))+sp.coo_matrix((np.ones(len(G)),(G[:,1],G[:,2])),shape=(nv,nv))
nc,lab=connected_components(A2,directed=False); fl=lab[G[:,0]]
vol=np.einsum('ij,ij->i',a[:,0],np.cross(a[:,1],a[:,2]))/6
for c in np.unique(fl):
    m=fl==c
    if m.sum()>100: print('comp faces',m.sum(),'signed vol',vol[m].sum().round(5),'area',ar[m].sum().round(3))
np.save('G_clean.npy',G)
# main body normals: radial check on shaft: faces on shaft side walls (|x| or |y|~0.35 , z 0.8..3.7)
nrm=cr/np.maximum(np.linalg.norm(cr,axis=1,keepdims=True),1e-30); cen=a.mean(1)
for nme,m in [('shaft side',(np.abs(np.abs(cen[:,0])-0.35)<0.004)|(np.abs(np.abs(cen[:,1])-0.35)<0.004)),]:
    m&=(cen[:,2]>0.9)&(cen[:,2]<3.6)&(np.abs(nrm[:,2])<0.2)
    dot=(nrm[:,:2]*cen[:,:2]).sum(1); print(nme,m.sum(),'outward',(dot[m]>0).sum(),'inward',(dot[m]<0).sum())
