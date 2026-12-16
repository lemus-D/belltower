import numpy as np
from scipy.spatial import cKDTree
def tjunction_repair2(V,C,F,passes=8,tol=3e-6):
    """T-junction repair that keeps flat colours: split-in vertices are fresh copies carrying the colour of the split triangle."""
    V=V.copy(); C=C.copy(); tot=0
    for it in range(passes):
        e=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); fi=np.tile(np.arange(len(F)),3)
        pk=np.rint(V*1e6).astype(np.int64); _,pid=np.unique(pk,axis=0,return_inverse=True); pid=pid.ravel()
        k=np.sort(pid[e],1); ue,inv_,cnt=np.unique(k,axis=0,return_inverse=True,return_counts=True); inv_=inv_.ravel()
        bm=cnt[inv_]==1; be=e[bm]; bf=fi[bm]
        if len(be)==0: break
        bpos=np.unique(be); bpid=pid[bpos]; _,fr_=np.unique(bpid,return_index=True); bv=bpos[fr_]
        tree=cKDTree(V[bv]); L=np.linalg.norm(V[be[:,1]]-V[be[:,0]],axis=1); mid=0.5*(V[be[:,0]]+V[be[:,1]])
        cand=tree.query_ball_point(mid,L/2+1e-7); splits={}
        for q,c in enumerate(cand):
            u,v=be[q]; d=V[v]-V[u]; l2=d@d; pts=[]
            for wi in c:
                w=bv[wi]
                if pid[w]==pid[u] or pid[w]==pid[v]: continue
                s_=(V[w]-V[u])@d/l2
                if s_<=1e-6 or s_>=1-1e-6: continue
                if np.linalg.norm(V[u]+s_*d-V[w])<tol: pts.append((s_,w))
            if pts: splits[q]=[w for _,w in sorted(pts)]
        if not splits: break
        kill=np.zeros(len(F),bool); new=[]; newV=[]; newC=[]; n_done=0; nv0=len(V)
        for q,ws_ in splits.items():
            f=bf[q]
            if kill[f]: continue
            u,v=be[q]; tri=F[f]; i=[a for a in range(3) if tri[a]==u and tri[(a+1)%3]==v][0]; x=tri[(i+2)%3]
            ids=[]
            for w in ws_:
                ids.append(nv0+len(newV)); newV.append(V[w]); newC.append(C[u])
            chain=[u]+ids+[v]
            for a in range(len(chain)-1): new.append((chain[a],chain[a+1],x))
            kill[f]=True; n_done+=1
        if newV: V=np.vstack([V,np.array(newV)]); C=np.vstack([C,np.array(newC,dtype=C.dtype)])
        F=np.vstack([F[~kill],np.array(new,dtype=np.int64)]); tot+=n_done
        print('  T-repair2 pass',it,'edges split',n_done,'of',len(splits))
    return V,C,F,tot
