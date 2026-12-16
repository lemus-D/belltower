import numpy as np
Y=np.load('Y.npy')
sides={'+x':(0,1),'-x':(0,-1),'+y':(1,1),'-y':(1,-1)}
bins=np.arange(0.70,1.12,0.01)
for nm,(ax,sg) in sides.items():
    o=1-ax; r=Y[:,ax]*sg; t=Y[:,o]
    m=(abs(t)<0.5)&(Y[:,2]<0.0)&(abs(t)>0.3)
    row=[]
    for b in bins:
        k=m&(r>=b)&(r<b+0.01)
        row.append(np.percentile(Y[k,2],50) if k.sum()>5 else np.nan)
    print(nm,' '.join(f'{b:.2f}:{z:.3f}' for b,z in zip(bins,row)))
# z histogram of vertices cheb>0.8
ch=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
k=(ch>0.8)&(ch<1.05)
h,e=np.histogram(Y[k,2],bins=np.arange(-0.16,0.0,0.005));print([(round(a,3),int(b)) for a,b in zip(e,h)])
# outer extents
k=(Y[:,2]<-0.05)
print('xmin',Y[k,0].min(),Y[k,0].max(),Y[k,1].min(),Y[k,1].max())
