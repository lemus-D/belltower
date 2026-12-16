import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
d=np.load(sys.argv[1]); Y,F=d['Y'],d['F']; nv=len(Y)
ui,uj,cnt=undirected(F,nv); print('verts',nv,'faces',len(F),'edges',len(ui),'nonmanifold edges',(cnt>2).sum(),'boundary edges',(cnt==1).sum())
E=edges_of(F); fw=E[:,0].astype(np.int64)*nv+E[:,1]; u,c=np.unique(fw,return_counts=True); print('same-dir dup edges',(c>1).sum())
loops=boundary_loops(F,nv); print('loops',len(loops),sorted([len(l) for l in loops])[::-1][:8])
