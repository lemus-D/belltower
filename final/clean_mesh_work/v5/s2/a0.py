import numpy as np
d=np.load('../w/final_local.npz'); r=d['rec']; F=d['F'].astype(np.int64)
Y=np.c_[r['x'],r['y'],r['z']].astype(np.float64); C=np.c_[r['r'],r['g'],r['b']]
print(len(Y),len(F))
ZC=1.14
zz=Y[F][:,:,2]
low=(zz<=ZC+1e-5).all(1)
print('low',low.sum(),'up',(~low).sum())
key=np.round(Y/1e-6).astype(np.int64); uk,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
Fw=inv[F]
def bnd(Fw):
    e=np.sort(np.concatenate([Fw[:,[0,1]],Fw[:,[1,2]],Fw[:,[2,0]]]),1)
    ue,c=np.unique(e,axis=0,return_counts=True); return ue[c==1]
b=bnd(Fw[low]); print('low boundary edges',len(b))
P=uk[np.unique(b)]*1e-6
print(P[:,2].min(),P[:,2].max())
x=P[:,0];y=P[:,1]
for nm,m in (('+x',np.abs(x-0.34741)<1e-5),('-x',np.abs(x+0.34888)<1e-5),('+y',np.abs(y-0.34987)<1e-5),('-y',np.abs(y+0.34631)<1e-5)):
    print(nm,m.sum())
b2=bnd(Fw[~low]); P2=uk[np.unique(b2)]*1e-6; print('up boundary verts',len(P2),P2[:,2].min(),P2[:,2].max())
# is up boundary just seam?
print('up boundary z>1.2:',(P2[:,2]>1.2).sum())
