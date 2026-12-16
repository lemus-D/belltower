import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *
R,ce2=frame()
X,C,F=read_mesh(W+'../../recon/dense/meshed-clean.ply')
Y=((X-ce2)@R.T).astype(np.float32); h=Y[:,2]
Cf=C.astype(np.int16); sky=(Cf[:,2]>Cf[:,0]+20)&(Cf.sum(1)>450)
np.save('Y_tmp.npy',Y)
m=(h>4.7)&(h<5.35)
# centre of cupola ring: use h 4.85..5.15
mm=(h>4.85)&(h<5.15)&(np.hypot(Y[:,0],Y[:,1])<0.4)
cx=(np.percentile(Y[mm,0],[2,98]).sum())/2; cy=(np.percentile(Y[mm,1],[2,98]).sum())/2
print('cupola centre',cx,cy, 'ext x',np.percentile(Y[mm,0],[2,98]),'y',np.percentile(Y[mm,1],[2,98]))
r=np.hypot(Y[:,0]-cx,Y[:,1]-cy)
for h0 in np.arange(4.60,6.25,0.04):
    s=(h>=h0)&(h<h0+0.04)&(r<0.5)
    t=s&~sky
    if t.sum()<10: print(f'{h0:.2f} few'); continue
    q=np.percentile(r[t],[10,50,90,98])
    qs=np.percentile(r[s],[50,98])
    print(f'{h0:.2f} n {s.sum():6d} sky {sky[s].mean():.2f} nonsky r p10 {q[0]:.3f} p50 {q[1]:.3f} p90 {q[2]:.3f} p98 {q[3]:.3f} | all p98 {qs[1]:.3f}')
