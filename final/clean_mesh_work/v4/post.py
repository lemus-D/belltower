import sys; sys.path.insert(0,'.')
from common2 import *; from meshlib import *
d=np.load('cache/s6e.npz'); Y,C,F=d['Y'],d['C'],d['F']; nv=len(Y)
lp=boundary_loops(F,nv); tris=[]; n=0
for l in lp:
    if 3<=len(l)<=24:
        P=Y[l]; per=np.linalg.norm(P-np.roll(P,1,0),axis=1).sum()
        if per<0.3: tris+=fill_loop(Y,l); n+=1
print('small loops filled',n,'tris',len(tris))
F2=np.concatenate([F,np.array(tris,np.int32)]) if tris else F
# drop new faces that create >2-face edges or duplicate existing faces
for _ in range(5):
    ui,uj,cnt=undirected(F2,nv); bad=np.nonzero(cnt>2)[0]
    if not len(bad): break
    bk=set((ui[bad].astype(np.int64)*nv+uj[bad]).tolist())
    a_=np.minimum(F2[:,[0,1,2]],F2[:,[1,2,0]]).astype(np.int64); b_=np.maximum(F2[:,[0,1,2]],F2[:,[1,2,0]]).astype(np.int64)
    keys=a_*nv+b_; hit=np.isin(keys,np.array(list(bk))).any(1); idx=np.nonzero(hit)[0]; new=idx[idx>=len(F)]
    print('nonmanifold',len(bad),'dropping new faces',len(new)); 
    if len(new)==0: break
    keep=np.ones(len(F2),bool); keep[new]=False; F2=F2[keep]
Q=Y[F2]; ar=np.linalg.norm(np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=1)/2; F2=F2[ar>1e-9]
ui,uj,cnt=undirected(F2,nv); print('final tris',len(F2),'nonmanifold',(cnt>2).sum(),'boundary',(cnt==1).sum())
np.savez('cache/s6f.npz',Y=Y,C=C,F=F2)
R,ce2=frame(); X=(Y.astype(np.float64)@R+ce2).astype(np.float32)
write_ply(W+'bell_tower_mesh_clean_v4.ply',X,C,F2); print('written')
