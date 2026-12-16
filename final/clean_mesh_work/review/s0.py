import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
Y,C,F=load()
print(len(Y),len(F)); print('bbox',Y.min(0),Y.max(0))
import scipy.sparse as sp, scipy.sparse.csgraph as cg
n=len(Y)
A=sp.coo_matrix((np.ones(len(F)*3),(F[:,[0,1,2]].ravel(),F[:,[1,2,0]].ravel())),shape=(n,n))
nc,lab=cg.connected_components(A,directed=False)
cnt=np.bincount(lab); o=np.argsort(-cnt)
print('components',nc,cnt[o[:10]])
for k in o[:8]:
    m=lab==k; print(k,cnt[k],Y[m].min(0).round(2),Y[m].max(0).round(2))
# edges
e=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1)
key=e[:,0].astype(np.int64)*n+e[:,1]; u,c=np.unique(key,return_counts=True)
print('edges',len(u),'boundary',(c==1).sum(),'nonmanifold',(c>2).sum())
# height profile: extents of verts per height bin
h=Y[:,2]
for h0 in np.arange(h.min(),h.max(),0.25):
    m=(h>=h0)&(h<h0+0.25)
    if m.sum()==0: continue
    p=Y[m]; print('h %.2f n=%7d x[%.2f,%.2f] y[%.2f,%.2f] maxr %.2f'%(h0,m.sum(),p[:,0].min(),p[:,0].max(),p[:,1].min(),p[:,1].max(),np.hypot(p[:,0],p[:,1]).max()))
