import numpy as np
Y=np.load('Y.npy');C=np.load('C.npy')
# per side radial profile: top surface (max z where z<0.0) for faces; use vertices
sides={'+x':(0,1),'-x':(0,-1),'+y':(1,1),'-y':(1,-1)}
bins=np.arange(0.70,1.16,0.01)
for nm,(ax,sg) in sides.items():
    o=1-ax
    r=Y[:,ax]*sg; t=Y[:,o]
    m=(abs(t)<0.5)&(Y[:,2]<0.0)
    print(nm)
    row=[]
    for b in bins:
        k=m&(r>=b)&(r<b+0.01)
        row.append(np.median(Y[k,2]) if k.sum()>5 else np.nan)
    print(' '.join(f'{b:.2f}:{z:.3f}' for b,z in zip(bins,row)))
# colour of step tops
ch=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
for lo,hi,lab in [(0.74,0.87,'landing'),(0.88,0.92,'t1'),(0.93,0.97,'t2'),(0.98,1.02,'t3'),(1.03,1.06,'plaza')]:
    k=(ch>=lo)&(ch<hi)&(Y[:,2]<-0.05)&(np.minimum(abs(Y[:,0]),abs(Y[:,1]))<0.5)
    print(lab,k.sum(),np.median(C[k],0),np.percentile(C[k],[10,90],axis=0).tolist())
