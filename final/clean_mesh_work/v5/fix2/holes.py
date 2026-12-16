import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
def boundary_pos_edges(Vn,Fn,tol=1e-6):
    pk=np.rint(Vn/tol).astype(np.int64); _,first,pid=np.unique(pk,axis=0,return_index=True,return_inverse=True); pid=pid.ravel()
    G=pid[Fn]; nv=pid.max()+1
    e=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]); ev=np.concatenate([Fn[:,[0,1]],Fn[:,[1,2]],Fn[:,[2,0]]])
    es=np.sort(e,1); k=es[:,0]*nv+es[:,1]; u,inv,cnt=np.unique(k,return_inverse=True,return_counts=True); inv=inv.ravel()
    b=cnt[inv]==1
    return pid,first,e[b],ev[b],nv
def snap_boundary(Vn,Fn,tol=2e-5):
    """merge boundary vertices that are within tol of each other (closes zero-width slits)"""
    pid,first,be,bev,nv=boundary_pos_edges(Vn,Fn)
    bp=np.unique(be); pos=Vn[first[bp]]
    tree=cKDTree(pos); pairs=tree.query_pairs(tol,output_type='ndarray')
    if len(pairs)==0: return Vn,0
    A=sp.coo_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(len(bp),len(bp))); nc,lab=connected_components(A,directed=False)
    # target position per cluster = position of lowest member
    tgt=np.zeros((nc,3)); seen=np.zeros(nc,bool)
    for i in range(len(bp)):
        if not seen[lab[i]]: seen[lab[i]]=True; tgt[lab[i]]=pos[i]
    cl_of_pid=-np.ones(nv,np.int64); cl_of_pid[bp]=lab
    vm=cl_of_pid[pid]>=0
    # only vertices in clusters of size>1 move
    sizes=np.bincount(lab); multi=sizes[cl_of_pid[pid].clip(0)]>1
    mv=vm&multi
    Vn=Vn.copy(); Vn[mv]=tgt[cl_of_pid[pid][mv]]
    return Vn,int(mv.sum())
def fill_holes(Vn,Cn,Fn,max_edges=80,max_ext=0.06):
    pid,first,be,bev,nv=boundary_pos_edges(Vn,Fn)
    if len(be)==0: return Vn,Cn,Fn,0,0
    nxt={}; 
    for (a,b),(va,vb) in zip(be,bev):
        nxt.setdefault(a,[]).append((b,va,vb))
    used=set(); newV=[];newC=[];newF=[]; nfill=0; nskip=0
    for (a0,b0) in be:
        if (a0,b0) in used: continue
        loop=[]; cur_a,cur_b=a0,b0; ok=True
        while True:
            lst=[t for t in nxt.get(cur_a,[]) if t[0]==cur_b and (cur_a,cur_b) not in used]
            if not lst: ok=False; break
            _,va,vb=lst[0]; used.add((cur_a,cur_b)); loop.append((cur_a,cur_b,va,vb))
            cur_a=cur_b; cands=[t for t in nxt.get(cur_a,[]) if (cur_a,t[0]) not in used]
            if not cands: ok=(cur_a==a0); break
            cur_b=cands[0][0]
            if cur_a==a0 and len(loop)>0 and (a0,b0) in used: break
            if len(loop)>max_edges+2: ok=False; break
        if not ok or len(loop)<3 or len(loop)>max_edges: nskip+=1; continue
        vi=np.array([l[2] for l in loop]); P=Vn[vi]
        if (P.max(0)-P.min(0)).max()>max_ext: nskip+=1; continue
        cpos=P.mean(0); ccol=Cn[vi].astype(float).mean(0)
        ci=len(Vn)+len(newV); newV.append(cpos); newC.append(np.rint(ccol).astype(np.uint8))
        for l in loop: newF.append((l[3],l[2],ci))      # boundary edge u->v in the existing face; fill face carries v->u
        nfill+=1
    if newV:
        Vn=np.vstack([Vn,np.array(newV)]); Cn=np.vstack([Cn,np.array(newC)]); Fn=np.vstack([Fn,np.array(newF,dtype=np.int64)])
    return Vn,Cn,Fn,nfill,nskip
