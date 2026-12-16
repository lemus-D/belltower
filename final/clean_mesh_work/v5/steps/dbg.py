import numpy as np
Vl=np.load('part_local_V.npy');Fl=np.load('part_F.npy');tg=np.load('part_Ftag.npy')
key=np.round(Vl*1e5).astype(np.int64)
uk,inv=np.unique(key,axis=0,return_inverse=True); Fw=inv.ravel()[Fl]
E=np.concatenate([Fw[:,[0,1]],Fw[:,[1,2]],Fw[:,[2,0]]]); T=np.concatenate([tg,tg,tg])
s=np.sort(E,1); ue,idx,cnt=np.unique(s,axis=0,return_index=True,return_counts=True)
b=ue[cnt==1]; print(len(b)); 
P=uk[b]/1e5
for k in range(0,len(b),90): print(P[k,0],P[k,1])
tt=T[idx[cnt==1]]; print(np.unique(tt,return_counts=True))
