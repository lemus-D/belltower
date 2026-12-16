import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
d=np.load('pw.npz'); P=d['P']; G=np.load('G_clean.npy'); nv=len(P)
a=P[G]; cr=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]); ar=0.5*np.linalg.norm(cr,axis=1); cen=a.mean(1)
el=np.stack([np.linalg.norm(a[:,1]-a[:,0],axis=1),np.linalg.norm(a[:,2]-a[:,1],axis=1),np.linalg.norm(a[:,0]-a[:,2],axis=1)],1)
q=4*np.sqrt(3)*ar/(el**2).sum(1)
def region(c):
    z=c[:,2]; ch=np.maximum(np.abs(c[:,0]),np.abs(c[:,1]))
    r=np.full(len(c),'other',dtype=object)
    r[(z<-0.1)]='ground/steps/underplate (z<-0.1)'
    r[(z>=-0.1)&(z<0.8)&(ch>0.80)]='steps/plaza (cheb>0.8)'
    r[(z>=-0.1)&(z<0.8)&(ch<=0.80)]='arcade (z -0.1..0.8)'
    r[(z>=0.8)&(z<3.0)]='shaft lower'
    r[(z>=3.0)&(z<3.8)]='clock stage'
    r[(z>=3.8)&(z<4.45)]='belfry openings'
    r[(z>=4.45)&(z<4.65)]='belfry rail/cornice'
    r[(z>=4.65)]='cupola/spire'
    return r
reg=region(cen)
names=['ground/steps/underplate (z<-0.1)','steps/plaza (cheb>0.8)','arcade (z -0.1..0.8)','shaft lower','clock stage','belfry openings','belfry rail/cornice','cupola/spire']
print('%-36s %8s %8s %8s %8s %8s'%('region','faces','q<1e-2','q<1e-3','a<1e-8','a<1e-10'))
for n in names:
    m=reg==n; print('%-36s %8d %8d %8d %8d %8d'%(n,m.sum(),(q[m]<1e-2).sum(),(q[m]<1e-3).sum(),(ar[m]<1e-8).sum(),(ar[m]<1e-10).sum()))
print('overall faces',len(G),'a<1e-8',(ar<1e-8).sum(),'a<1e-10',(ar<1e-10).sum(),'a<1e-12',(ar<1e-12).sum(),'q<1e-3',(q<1e-3).sum(),'q<1e-4',(q<1e-4).sum(),'q<1e-5',(q<1e-5).sum())
print('median area',np.median(ar),'p1',np.percentile(ar,1),'max edge',el.max(),'faces w/ edge>0.1:',(el.max(1)>0.1).sum())
# very-thin & big: longest edge > 0.02 and q<1e-3
m=(q<1e-3)&(el.max(1)>0.02); print('needle faces (q<1e-3 and longest edge>2cm-units):',m.sum())
for n in names:
    mm=m&(reg==n)
    if mm.sum(): print('   ',n,mm.sum(),'e.g. at',cen[mm][0].round(3))
# boundary edges region
e=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]); es=np.sort(e,1); k=es[:,0]*nv+es[:,1]
uk,iv,cnt=np.unique(k,return_inverse=True,return_counts=True); ue=np.stack([uk//nv,uk%nv],1)
be=ue[cnt==1]; mid=(P[be[:,0]]+P[be[:,1]])/2; rb=region(mid)
print('boundary edges 599 by region:'); 
for n in names:
    m=rb==n; 
    if m.sum(): 
        print('  ',n,m.sum(),'total length',np.linalg.norm(P[be[m,0]]-P[be[m,1]],axis=1).sum().round(3))
# loops
B=sp.coo_matrix((np.ones(len(be)),(be[:,0],be[:,1])),shape=(nv,nv)); n2,l2=connected_components(B,directed=False)
ll=l2[be[:,0]]; ul=np.unique(ll); print('loops',len(ul))
big=[]
for l in ul:
    m=ll==l; pts=P[np.unique(be[m])]; big.append((np.linalg.norm(P[be[m,0]]-P[be[m,1]],axis=1).sum(),m.sum(),pts.mean(0)))
big.sort(key=lambda t:-t[0]); print('largest loops by perimeter (units):')
for p,n,c in big[:12]: print('   perim %.4f edges %d at %s'%(p,n,c.round(3)))
print('perimeter dist: >0.05:',sum(1 for b in big if b[0]>0.05),' >0.01:',sum(1 for b in big if b[0]>0.01),' <=0.01:',sum(1 for b in big if b[0]<=0.01))
# inward shaft faces
nrm=cr/np.maximum(np.linalg.norm(cr,axis=1,keepdims=True),1e-30)
sh=((np.abs(np.abs(cen[:,0])-0.35)<0.004)|(np.abs(np.abs(cen[:,1])-0.35)<0.004))&(cen[:,2]>0.9)&(cen[:,2]<3.6)&(np.abs(nrm[:,2])<0.2)
dot=(nrm[:,:2]*cen[:,:2]).sum(1); inw=sh&(dot<0); print('shaft inward faces',inw.sum()); 
if inw.sum(): print('  z range',cen[inw][:,2].min().round(3),cen[inw][:,2].max().round(3),' mean pos',cen[inw].mean(0).round(3), 'total area',ar[inw].sum())
np.save('q.npy',q); np.save('ar.npy',ar)
