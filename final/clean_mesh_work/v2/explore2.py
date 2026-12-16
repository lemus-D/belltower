import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *
R,ce2=frame()
X,C,F=read_mesh(W+'../../recon/dense/meshed-clean.ply')
Y=((X-ce2)@R.T).astype(np.float32); h=Y[:,2]; cheb=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
Cf=C.astype(np.int16)
sky=(Cf[:,2]>Cf[:,0]+20)&(Cf.sum(1)>3*150)
print('sky-ish verts',sky.sum())
for h0 in np.arange(-0.25,6.3,0.25):
    m=(h>=h0)&(h<h0+0.25)
    print(f'{h0:5.2f} n {m.sum():8d} sky {sky[m].mean():.3f}')
g=(h<-0.05)
print('ground cheb hist'); 
for c0 in np.arange(0.6,2.2,0.1):
    m=g&(cheb>=c0)&(cheb<c0+0.1); print(f'{c0:.1f} n {m.sum()} h mean {h[m].mean() if m.sum() else 0:.3f} green {((Cf[m,1]>Cf[m,0]+10)).mean() if m.sum() else 0:.2f}')
# mean colour by height of sky verts
print('sky colour mean', C[sky].mean(0))
