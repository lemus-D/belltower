import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work")
import numpy as np, time
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from qa_common import *
P,C,T=read_ply('bell_tower_mesh_clean_v2.ply')
cen,up,s,hlo,hhi=frame()
print('scale splat->colmap',s,'height colmap units',(hhi-hlo)*s)
# axis frame: tower axis is through cen along up; but cen is orbit centre; refine below
Q=P-cen; h=Q@up
print('bbox',P.min(0),P.max(0)); print('h range',h.min(),h.max(),'H=',h.max()-h.min())
nV,nF=len(P),len(T)
print('V',nV,'F',nF,'unused verts',nV-len(np.unique(T)),'nan',np.isnan(P).sum(),'idx range',T.min(),T.max())
# components
E=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]])
A=coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(nV,nV))
nc,lab=connected_components(A,directed=False)
used=np.zeros(nV,bool); used[T.ravel()]=True
cnt=np.bincount(lab[T[:,0]],minlength=nc)
order=np.argsort(-cnt)
print('components (with faces):',(cnt>0).sum())
for k in order[:10]:
    if cnt[k]==0: break
    m=lab==k; print(' comp',k,'faces',cnt[k],'verts',m.sum(),'h',h[m].min().round(3),h[m].max().round(3),'bbox',P[m].min(0).round(2),P[m].max(0).round(2))
# edges
Es=np.sort(E,1); key=Es[:,0]*nV+Es[:,1]
uk,inv,ct=np.unique(key,return_inverse=True,return_counts=True)
print('edges',len(uk),'boundary',(ct==1).sum(),'nonmanifold(>2)',(ct>2).sum())
# directed-edge consistency
dk=E[:,0]*nV+E[:,1]; ud,dc=np.unique(dk,return_counts=True)
print('directed edges used >1 time (orientation conflicts/nonmanifold):',(dc>1).sum())
# edges with 2 faces whose directions agree => flipped neighbour
rev=ud[:,None] if False else None
ur=(ud%nV)*nV+(ud//nV)
has_rev=np.isin(ud,ur)
print('directed edges lacking reverse (boundary or inconsistent):',(~has_rev).sum())
# boundary loops
bk=uk[ct==1]; b0=bk//nV; b1=bk%nV
bv=np.unique(np.concatenate([b0,b1])); mp=-np.ones(nV,int); mp[bv]=np.arange(len(bv))
B=coo_matrix((np.ones(len(b0)),(mp[b0],mp[b1])),shape=(len(bv),)*2)
nl,ll=connected_components(B,directed=False)
print('boundary loops',nl)
rows=[]
for l in range(nl):
    m=bv[ll==l]; p=P[m]; ne=((ll[mp[b0]]==l)).sum()
    per=0
    sel=ll[mp[b0]]==l; per=np.linalg.norm(P[b0[sel]]-P[b1[sel]],axis=1).sum()
    q=p-cen; hh=q@up; rr=np.linalg.norm(q-np.outer(hh,up),axis=1)
    rows.append((per,len(m),hh.mean(),rr.mean(),p.mean(0)))
rows.sort(key=lambda r:-r[0])
for r in rows[:40]: print('  loop perim %.4f nv %d h %.3f r %.3f ctr %s'%(r[0],r[1],r[2],r[3],r[4].round(3)))
np.save('qa_boundary_loops.npy',np.array([[r[0],r[1],r[2],r[3],*r[4]] for r in rows]))
# nonmanifold vertices (fan check): vertex's incident triangles form >1 fan
# count boundary-edge degree per vertex: >2 means pinch
deg=np.bincount(np.concatenate([b0,b1]),minlength=nV)
print('vertices with >2 boundary edges (pinch points):',(deg>2).sum())
nm=uk[ct>2]; 
if len(nm):
    v=np.unique(np.concatenate([nm//nV,nm%nV])); q=P[v]-cen; hh=q@up
    print('nonmanifold edge verts h range',hh.min(),hh.max(),'n',len(v),'ctr',P[v].mean(0))
# triangles
a,b,c=P[T[:,0]],P[T[:,1]],P[T[:,2]]
n=np.cross(b-a,c-a); area=np.linalg.norm(n,axis=1)/2
el=np.stack([np.linalg.norm(b-c,axis=1),np.linalg.norm(c-a,axis=1),np.linalg.norm(a-b,axis=1)],1)
Hh=(h.max()-h.min())
print('area pct',np.percentile(area,[0,1,50,99,100]),'edge len med',np.median(el),'max',el.max(), 'max/Hh',el.max()/Hh)
print('zero-area (<1e-14):',(area<1e-14).sum(),' <1e-10:',(area<1e-10).sum())
# min angle
def ang(l0,l1,l2): return np.degrees(np.arccos(np.clip((l1**2+l2**2-l0**2)/(2*l1*l2+1e-30),-1,1)))
A0=ang(el[:,0],el[:,1],el[:,2]);A1=ang(el[:,1],el[:,0],el[:,2]);A2=180-A0-A1
mn=np.minimum(np.minimum(A0,A1),A2); mx=np.maximum(np.maximum(A0,A1),A2)
print('min angle pct',np.percentile(mn,[0.1,1,5,50]),'tris min<1deg',(mn<1).sum(),'<5deg',(mn<5).sum(),'max angle>170',(mx>170).sum())
asp=el.max(1)**2/(2*np.maximum(area,1e-30)*1.0)
print('long edges >2% H',(el.max(1)>0.02*Hh).sum(),' >5%',(el.max(1)>0.05*Hh).sum())
big=np.where(el.max(1)>0.02*Hh)[0]
if len(big):
    ctr=((a+b+c)/3)[big]; q=ctr-cen; print(' long-edge tri centroid mean',ctr.mean(0),'h range',(q@up).min(),(q@up).max())
dup=np.sort(T,1); _,dc2=np.unique(dup[:,0]*nV*nV+dup[:,1]*nV+dup[:,2],return_counts=True)
print('duplicate faces',(dc2>1).sum(),' degenerate index faces',((T[:,0]==T[:,1])|(T[:,1]==T[:,2])|(T[:,0]==T[:,2])).sum())
# signed volume
vol=np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6
print('signed volume',vol,'(positive => outward orientation)')
np.savez('qa1_tri.npz',area=area,mn=mn,mx=mx,emax=el.max(1))
