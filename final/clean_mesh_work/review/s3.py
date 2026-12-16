import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
Y,C,F=load()
# deck height: vertices with r between 0.45 and 0.7 in h 0.6-1.2
r=np.hypot(Y[:,0],Y[:,1]); h=Y[:,2]
for rr in (0.4,0.5,0.6,0.7):
    m=(abs(r-rr)<0.03)&(h>0.5)&(h<1.3)
    print('deck r~%.1f: n=%d h pctl'%(rr,m.sum()),np.percentile(h[m],[5,50,95]).round(3) if m.sum() else '')
# axis-aligned deck: along x axis, y~0
m=(abs(Y[:,1])<0.03)&(Y[:,0]>0)&(h>0.6)&(h<1.3)
for x0 in np.arange(0.3,0.8,0.05):
    mm=m&(abs(Y[:,0]-x0)<0.025)
    if mm.sum(): print('x=%.2f hmax %.3f hmin %.3f n=%d'%(x0,h[mm].max(),h[mm].min(),mm.sum()))
# spire
for h0 in np.arange(5.3,6.3,0.1):
    mm=(h>=h0)&(h<h0+0.1); 
    if mm.sum(): print('h %.2f r max %.3f n=%d'%(h0,r[mm].max(),mm.sum()))
# cupola slice h 4.9-5.0: radial hist
for lo,hi in ((4.85,4.95),(5.0,5.1),(5.15,5.25)):
    m=(h>lo)&(h<hi); th=np.degrees(np.arctan2(Y[m,1],Y[m,0])); rr=r[m]
    print('slice',lo,'r pctl',np.percentile(rr,[1,25,50,75,99]).round(3))
    # inner radius per angle bin: min r
    bins=np.arange(-180,181,15); s=[]
    for b0 in bins[:-1]:
        q=(th>=b0)&(th<b0+15); s.append(rr[q].min() if q.sum() else np.nan)
    print(np.round(s,2))
# belfry arch hole check: boundary edges by height
n=len(Y)
e=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1); key=e[:,0].astype(np.int64)*n+e[:,1]
u,inv,c=np.unique(key,return_inverse=True,return_counts=True)
be=e[np.isin(inv,np.nonzero(c==1)[0])] if False else None
ub=u[c==1]; a=(ub//n).astype(int); b=(ub%n).astype(int)
hb=(h[a]+h[b])/2
print('boundary edges by height'); print(np.histogram(hb,bins=np.arange(-0.2,6.4,0.4)))
