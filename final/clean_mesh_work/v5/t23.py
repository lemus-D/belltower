import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *
import scipy.ndimage as ndi
Y,C,F=load_v4(); cen=Y[F].mean(1); x,y,z=cen.T
# loggia free-space junk candidates
PT=[(0.136,0.374),(0.596,0.745)]
def in_pier(t,s):
    a=np.abs(t); return (s>0.57)&(((a>0.12)&(a<0.385))|(a>0.585))
cheb=np.maximum(abs(x),abs(y)); axis=(abs(y)>=abs(x)); t=np.where(axis,x,y); s=np.where(axis,abs(y),abs(x))
cand=(cheb>0.385)&(cheb<0.70)&(z>0.0)&(z<0.44)&~in_pier(t,s)
print('candidate faces',cand.sum())
idx=np.nonzero(cand)[0]; P=cen[idx]
# cluster on 0.02 voxel grid via connected components
g=np.floor(P/0.02).astype(int); g-=g.min(0); vol=np.zeros(g.max(0)+1,bool); vol[tuple(g.T)]=True
lab,n=ndi.label(vol,structure=np.ones((3,3,3))); l=lab[tuple(g.T)]
cnt=np.bincount(l,minlength=n+1)
order=np.argsort(-cnt[1:])+1
res=[]
for k in order[:25]:
    Q=P[l==k]; print('cluster faces=%5d centre=%s bbox_min=%s bbox_max=%s'%(cnt[k],Q.mean(0).round(3).tolist(),Q.min(0).round(3).tolist(),Q.max(0).round(3).tolist()))
    res.append(dict(faces=int(cnt[k]),centre=Q.mean(0).round(3).tolist(),bbox_min=Q.min(0).round(3).tolist(),bbox_max=Q.max(0).round(3).tolist()))
json.dump(res,open('t23_junk.json','w'))
# teal (vault) colour distribution
tl=(C[:,1].astype(int)>C[:,0]+25)&(C[:,2].astype(int)>C[:,0]+15)
print('teal verts',tl.sum(),'z range',np.percentile(Y[tl,2],[1,50,99]))
