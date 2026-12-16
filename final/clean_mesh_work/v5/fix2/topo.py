import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
def posweld(Y,F,tol=1e-6):
    pk=np.rint(Y/tol).astype(np.int64); _,first,pid=np.unique(pk,axis=0,return_index=True,return_inverse=True); pid=pid.ravel()
    return pid,first
def analyse(Y,F,verbose=True):
    pid,first=posweld(Y,F); G=pid[F]; nv=pid.max()+1
    deg=(G[:,0]==G[:,1])|(G[:,1]==G[:,2])|(G[:,0]==G[:,2]); 
    e=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]); es=np.sort(e,1); k=es[:,0]*nv+es[:,1]
    u,inv,cnt=np.unique(k,return_inverse=True,return_counts=True)
    bnd=u[cnt==1]; nm=u[cnt>2]
    out={'degenerate':int(deg.sum()),'boundary_edges':len(bnd),'nonmanifold_edges':len(nm)}
    # boundary loops
    if len(bnd):
        a=bnd//nv; b=bnd%nv; A=sp.coo_matrix((np.ones(len(a)),(a,b)),shape=(nv,nv)); nc,lab=connected_components(A,directed=False)
        ls=np.unique(lab[a]); out['boundary_loops']=len(ls)
        Yp=Y[first]; info=[]
        for l in ls:
            m=lab[a]==l; vs=np.unique(np.r_[a[m],b[m]]); P=Yp[vs]; info.append((int(m.sum()),P.mean(0),P.min(0),P.max(0)))
        out['loops']=sorted(info,key=lambda t:-t[0])
    A=sp.coo_matrix((np.ones(3*len(G)),(np.r_[G[:,0],G[:,1],G[:,2]],np.r_[G[:,1],G[:,2],G[:,0]])),shape=(nv,nv))
    nc,lab=connected_components(A,directed=False); out['components']=nc
    return out
if __name__=='__main__':
    from R import load
    Y,C,F=load(sys.argv[1]); o=analyse(Y,F)
    for k,v in o.items():
        if k!='loops': print(k,v)
    for n,c,lo,hi in o.get('loops',[])[:40]: print(n,c.round(3),(hi-lo).round(4))
