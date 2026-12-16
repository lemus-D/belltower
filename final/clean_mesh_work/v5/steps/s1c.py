import numpy as np
Y=np.load('Y.npy')
sides={'+x':(0,1),'-x':(0,-1),'+y':(1,1),'-y':(1,-1)}
bins=np.arange(0.70,1.10,0.01)
for nm,(ax,sg) in sides.items():
    o=1-ax; r=Y[:,ax]*sg; t=Y[:,o]
    m=(abs(t)<0.45)&(abs(t)>0.0)&(Y[:,2]<0.0)
    row=[]
    for b in bins:
        k=m&(r>=b)&(r<b+0.01)
        row.append(np.percentile(Y[k,2],90) if k.sum()>5 else np.nan)
    print(nm,' '.join(f'{b:.2f}:{z:.3f}' for b,z in zip(bins,row)))
