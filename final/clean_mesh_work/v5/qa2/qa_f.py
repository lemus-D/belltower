import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
d=np.load('pw.npz'); P=d['P']; G=np.load('G_clean.npy'); nv=len(P)
e=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]); es=np.sort(e,1); k=es[:,0]*nv+es[:,1]
uk,iv,cnt=np.unique(k,return_inverse=True,return_counts=True); ue=np.stack([uk//nv,uk%nv],1)
def grp(mid):
    x,y,z=mid.T; out=[]
    for a,b,c in mid:
        if c>3.8: out.append('belfry (z>3.8)')
        elif abs(max(abs(a),abs(b))-0.729)<0.01: out.append('arcade outer face cheb0.729 z~0.57 (arch spandrel/keystone line)')
        elif abs(max(abs(a),abs(b))-0.348)<0.01: out.append('arcade inner wall cheb0.348 z -0.03..0.2 (door panel/jamb)')
        elif abs(max(abs(a),abs(b))-0.575)<0.01 : out.append('arcade y/x=+-0.575 z~0.404')
        else: out.append('other')
    return np.array(out)
for nm,sel in [('boundary',cnt==1),('non-manifold',cnt>2)]:
    ee=ue[sel]; mid=(P[ee[:,0]]+P[ee[:,1]])/2; g=grp(mid)
    print(nm,'edges',len(ee)); 
    for u in np.unique(g): print('   %-70s %d'%(u,(g==u).sum()))
    if nm=='boundary':
        for u in np.unique(g):
            m=g==u; B=sp.coo_matrix((np.ones(m.sum()),(ee[m,0],ee[m,1])),shape=(nv,nv)); n2,l2=connected_components(B,directed=False); print('       loops:',len(np.unique(l2[ee[m,0]])))
# belfry boundary details
ee=ue[cnt==1]; mid=(P[ee[:,0]]+P[ee[:,1]])/2; mb=mid[:,2]>3.8
print('belfry boundary edges:'); 
B=sp.coo_matrix((np.ones(mb.sum()),(ee[mb,0],ee[mb,1])),shape=(nv,nv)); n2,l2=connected_components(B,directed=False); ll=l2[ee[mb,0]]
for l in np.unique(ll):
    m=ll==l; pts=P[np.unique(ee[mb][m])]; print('  loop edges',m.sum(),'bbox',pts.min(0).round(3),pts.max(0).round(3),'perim',np.linalg.norm(P[ee[mb][m,0]]-P[ee[mb][m,1]],axis=1).sum().round(4))
# floaters
a=np.load('pw.npz'); 
