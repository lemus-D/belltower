import numpy as np
d=np.load('d4.npz'); Yw=d['Yw'];Fw=d['Fw'];lab=d['lab']
e=np.sort(np.concatenate([Fw[:,[0,1]],Fw[:,[1,2]],Fw[:,[2,0]]]),1); fi=np.tile(np.arange(len(Fw)),3)
ue,ei,cnt=np.unique(e,axis=0,return_inverse=True,return_counts=True); ei=ei.ravel()
bad=np.nonzero(cnt>2)[0]
c0=np.array([-0.024,0.332,3.372])
mid=Yw[ue[bad]].mean(1); r=np.hypot(mid[:,0]-c0[0],mid[:,2]-c0[2]); sel=(mid[:,1]>0)&(r<0.35)
import collections
print(collections.Counter(zip(np.round(r[sel],3),np.round(mid[sel,1],3))).most_common(20))
# faces around a sample bad edge
b=bad[sel][0]; fs=fi[ei==b]; print('faces',fs,'labels',lab[fs])
for f in fs: print(np.round(Yw[Fw[f]],4).tolist())
# component bboxes of the 4 big clock comps
cs=np.bincount(lab)
for l in np.nonzero((cs>=1900)&(cs<30000))[0][:20]:
    m=lab==l; v=Yw[np.unique(Fw[m])]; print(l,cs[l],np.round(v.min(0),3),np.round(v.max(0),3))
