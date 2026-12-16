import numpy as np, scipy.sparse as sp
def edges_of(F):
    E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],0)
    return E
def undirected(F,nv):
    E=edges_of(F); a=np.minimum(E[:,0],E[:,1]).astype(np.int64); b=np.maximum(E[:,0],E[:,1]).astype(np.int64)
    key=a*nv+b; u,cnt=np.unique(key,return_counts=True)
    return (u//nv).astype(np.int32),(u%nv).astype(np.int32),cnt
def adjacency(F,nv):
    i,j,_=undirected(F,nv)
    return np.concatenate([i,j]),np.concatenate([j,i])
def face_normals(X,F):
    n=np.cross(X[F[:,1]]-X[F[:,0]],X[F[:,2]]-X[F[:,0]]); return n
def vertex_normals(X,F):
    N=np.zeros((len(X),3),np.float64)
    for s in range(0,len(F),2_000_000):
        f=F[s:s+2_000_000]; fn=face_normals(X,f)
        for k in range(3):
            for d in range(3): N[:,d]+=np.bincount(f[:,k],weights=fn[:,d],minlength=len(X))
    N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-20
    return N.astype(np.float32)
def compact(X,C,F,keep_faces=None):
    if keep_faces is not None: F=F[keep_faces]
    used=np.zeros(len(X),bool); used[F.ravel()]=True
    remap=-np.ones(len(X),np.int64); remap[used]=np.arange(used.sum())
    return X[used],C[used],remap[F].astype(np.int32),np.nonzero(used)[0]
def components(F,nv):
    i,j=adjacency(F,nv)
    A=sp.coo_matrix((np.ones(len(i),np.int8),(i,j)),shape=(nv,nv)).tocsr()
    n,lab=sp.csgraph.connected_components(A,directed=False)
    return n,lab
def boundary_loops(F,nv):
    E=edges_of(F)
    fw=E[:,0].astype(np.int64)*nv+E[:,1]; bw=E[:,1].astype(np.int64)*nv+E[:,0]
    keys=np.sort(fw)
    pos=np.searchsorted(keys,bw); pos[pos>=len(keys)]=len(keys)-1
    has=keys[pos]==bw
    B=E[~has]   # directed boundary half-edges a->b
    nxt={}
    for a,b in B: nxt.setdefault(int(a),[]).append(int(b))
    loops=[]
    while nxt:
        a0=next(iter(nxt)); loop=[a0]; a=a0
        while True:
            lst=nxt.get(a)
            if not lst: break
            b=lst.pop()
            if not lst: del nxt[a]
            if b==a0: break
            loop.append(b); a=b
        loops.append(loop)
    return loops
def fill_loop(X,loop):
    """loop traversed along existing boundary half-edges a->b; return triangles filling it (ear clipping, min-area ear)."""
    P=list(reversed(loop)); tris=[]
    while len(P)>3:
        n=len(P); Q=X[P].astype(np.float64)
        prev=np.roll(Q,1,0); nx=np.roll(Q,-1,0)
        area=np.linalg.norm(np.cross(Q-prev,nx-Q),axis=1)
        # prefer ears with shortest diagonal
        diag=np.linalg.norm(nx-prev,axis=1)
        k=int(np.argmin(diag+1e-3*area))
        tris.append((P[k-1],P[k],P[(k+1)%n])); del P[k]
    tris.append((P[0],P[1],P[2]))
    return tris
def smoothstep(a,b,x):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)

def loop_orient_sign(P):
    x,y=P[:,0],P[:,1]; return np.sign(np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y))
def ccw_sorted(loop,P,cen=(0,0)):
    """Return loop vertex ids sorted CCW by polar angle about cen (assumes star-shaped), plus sign of original traversal."""
    ang=np.arctan2(P[:,1]-cen[1],P[:,0]-cen[0]); o=np.argsort(ang)
    return [loop[k] for k in o], ang[o]
def _param(X,L,cen):
    P=X[L]; sgn=loop_orient_sign(P[:,:2]-np.array(cen)[None])
    ids=list(L)
    if sgn<0: ids=ids[::-1]
    P=X[ids]; a=np.arctan2(P[:,1]-cen[1],P[:,0]-cen[0])
    k0=int(np.argmin(a)); ids=ids[k0:]+ids[:k0]; P=X[ids]; a=np.arctan2(P[:,1]-cen[1],P[:,0]-cen[0])
    da=np.diff(np.concatenate([a,[a[0]+2*np.pi]])); da=(da+np.pi)%(2*np.pi)-np.pi; da=np.clip(da,0,None)
    u=a[0]+np.concatenate([[0],np.cumsum(da)[:-1]])*(2*np.pi/da.sum())
    return ids,u,sgn
def bridge(X,loopA,loopB,cen=(0,0),famY=None):
    """Triangulate the band between two roughly star-shaped loops by merging monotone angle parameters. Each triangle carries the reverse
    of the existing boundary half-edge of its loop. Returns list of triangles."""
    ia,aa,sa=_param(X,loopA,cen); ib,ab,sb=_param(X,loopB,cen)
    na,nb=len(ia),len(ib); tris=[]; i=j=0
    if famY is None: famY=sa>0
    while i<na or j<nb:
        a0,a1=ia[i%na],ia[(i+1)%na]; b0,b1=ib[j%nb],ib[(j+1)%nb]
        ta=aa[(i+1)%na]+(2*np.pi if (i+1)>=na else 0); tb=ab[(j+1)%nb]+(2*np.pi if (j+1)>=nb else 0)
        if j>=nb or (i<na and ta<=tb):
            tris.append((a1,a0,b0) if famY else (a0,a1,b0)); i+=1
        else:
            tris.append((b0,b1,a0) if famY else (b1,b0,a0)); j+=1
    return tris

def split_pinches(loop):
    """Split a closed vertex sequence that revisits vertices into simple sub-loops."""
    out=[]; stack=[]; pos={}
    for v in loop:
        if v in pos:
            k=pos[v]; sub=stack[k:]
            for u in sub[1:]: del pos[u]
            stack=stack[:k+1]
            if len(sub)>=3: out.append(sub)
        else:
            pos[v]=len(stack); stack.append(v)
    if len(stack)>=3: out.append(stack)
    return out

def split_edges(Y,F,selfn,needs_ids=False):
    """Split every undirected edge for which selfn(lengths)->bool mask is True at its midpoint (crack-free: shared midpoints). Returns Y2,F2,(parent index pairs)."""
    nv=len(Y); a=np.concatenate([F[:,0],F[:,1],F[:,2]]).astype(np.int64); b=np.concatenate([F[:,1],F[:,2],F[:,0]]).astype(np.int64)
    key=np.minimum(a,b)*nv+np.maximum(a,b); u,inv=np.unique(key,return_inverse=True)
    ua,ub=(u//nv),(u%nv); L=np.linalg.norm(Y[ua]-Y[ub],axis=1); sel=selfn(L,ua,ub,Y) if needs_ids else selfn(L)
    mid=-np.ones(len(u),np.int64); mid[sel]=nv+np.arange(sel.sum())
    Ym=(Y[ua[sel]]+Y[ub[sel]])/2; Y2=np.concatenate([Y,Ym.astype(np.float32)])
    nf=len(F); inv=inv.reshape(3,nf).T; S=sel[inv]; M=mid[inv]; cnt=S.sum(1)
    out=[F[cnt==0]]
    def rot(idx,k):
        f=F[idx]; s=np.arange(3)[None]; col=(s+k[:,None])%3
        v=np.take_along_axis(f,col,1); m=np.take_along_axis(M[idx],col,1); return v,m
    i1=np.nonzero(cnt==1)[0]
    if len(i1):
        k=np.argmax(S[i1],1); v,m=rot(i1,k); m0=m[:,0]
        out+= [np.stack([v[:,0],m0,v[:,2]],1),np.stack([m0,v[:,1],v[:,2]],1)]
    i2=np.nonzero(cnt==2)[0]
    if len(i2):
        k=(np.argmin(S[i2],1)+1)%3   # rotate so that unsplit edge becomes edge 2
        v,m=rot(i2,k); m0,m1=m[:,0],m[:,1]
        d1=np.linalg.norm(Y2[v[:,0]]-Y2[m1],axis=1); d2=np.linalg.norm(Y2[m0]-Y2[v[:,2]],axis=1); use1=d1<=d2
        out+=[np.stack([m0,v[:,1],m1],1)]
        t1=np.where(use1[:,None],np.stack([v[:,0],m0,m1],1),np.stack([v[:,0],m0,v[:,2]],1))
        t2=np.where(use1[:,None],np.stack([v[:,0],m1,v[:,2]],1),np.stack([m0,m1,v[:,2]],1))
        out+=[t1,t2]
    i3=np.nonzero(cnt==3)[0]
    if len(i3):
        v=F[i3]; m=M[i3]
        out+=[np.stack([v[:,0],m[:,0],m[:,2]],1),np.stack([m[:,0],v[:,1],m[:,1]],1),np.stack([m[:,2],m[:,1],v[:,2]],1),np.stack([m[:,0],m[:,1],m[:,2]],1)]
    return Y2,np.concatenate(out).astype(np.int32)
