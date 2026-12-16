import numpy as np
d=np.load('d4.npz'); Yw=d['Yw'];Fw=d['Fw'];lab=d['lab']
e=np.sort(np.concatenate([Fw[:,[0,1]],Fw[:,[1,2]],Fw[:,[2,0]]]),1)
ue,cnt=np.unique(e,axis=0,return_counts=True)
b=ue[cnt==1]; P=Yw[b].mean(1)
print(len(b)); 
from scipy.cluster.hierarchy import fcluster, linkage
Z=linkage(P,'single'); cl=fcluster(Z,0.03,'distance')
for c in np.unique(cl):
    m=cl==c; print(c,m.sum(),np.round(P[m].min(0),3),np.round(P[m].max(0),3))
