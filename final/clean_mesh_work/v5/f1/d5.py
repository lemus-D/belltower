import numpy as np
d=np.load('d4.npz'); Yw=d['Yw'];Fw=d['Fw'];lab=d['lab']
cen=Yw[Fw].mean(1); nrm=np.cross(Yw[Fw[:,1]]-Yw[Fw[:,0]],Yw[Fw[:,2]]-Yw[Fw[:,0]]); nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-30
c0=np.array([-0.024,0.332,3.372])
r=np.hypot(cen[:,0]-c0[0],cen[:,2]-c0[2])
sel=(r<0.30)&(cen[:,1]>0.0)&(cen[:,1]<0.4)
print(sel.sum())
main=lab==0
for name,m in (('main',sel&main),('other',sel&~main)):
    idx=np.nonzero(m)[0]; print(name,len(idx))
    # histogram by (y rounded 0.002, normal major axis)
    ny=np.round(cen[idx,1],3); 
    import collections
    cc=collections.Counter(zip(np.round(cen[idx,1],3),np.round(nrm[idx,1],1)))
    for k,v in sorted(cc.items()): 
        if v>20: print(k,v)
    print('r range main-wall faces by y bucket')
