import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,W:='C:/Colmap/belltower_proj/final/clean_mesh_work/v3')
from load import *
from meshlib import *
Y,C,F=load_v4(); nv=len(Y)
ui,uj,cnt=undirected(F,nv); print('edges',len(ui),'boundary',(cnt==1).sum(),'nonmanifold',(cnt>2).sum())
n,lab=components(F,nv); cc=np.bincount(lab[F[:,0]],minlength=n); print('components',n,sorted(cc)[::-1][:15])
loops=boundary_loops(F,nv); print('loops',len(loops))
rows=[]
for l in loops:
    P=Y[l]; per=float(np.linalg.norm(P-np.roll(P,1,0),axis=1).sum()); rows.append((per,len(l),P.mean(0).round(3).tolist(),P.min(0).round(3).tolist(),P.max(0).round(3).tolist()))
rows.sort(key=lambda r:-r[0])
for r in rows[:50]: print('per=%.3f n=%d c=%s min=%s max=%s'%r)
print('small loops (<0.1 perimeter):',sum(r[0]<0.1 for r in rows),' 0.1-0.5:',sum(0.1<=r[0]<0.5 for r in rows))
json.dump([dict(perimeter=r[0],nverts=r[1],centre=r[2],bbox_min=r[3],bbox_max=r[4]) for r in rows],open('t18_loops.json','w'))
np.save('t18_lab.npy',lab)
# smaller comps
for k in np.argsort(-cc)[1:30]:
    m=lab==k; P=Y[m]; print('comp',k,'tris',cc[k],'centre',P.mean(0).round(3).tolist(),'bbox',P.min(0).round(3).tolist(),P.max(0).round(3).tolist())
