import numpy as np
d=np.load('../w/v4top.npz'); Y=d['Y'];C=d['C'].astype(float)
for nm,ax,sg in (('+y',1,1),('-x',0,-1),('-y',1,-1),('+x',0,1)):
    s=sg*Y[:,ax]
    m=(np.abs(s-(0.347-0.005*Y[:,2]))<0.004)&(Y[:,2]>1.3)&(Y[:,2]<3.6)
    c=C[m]; print(nm,m.sum(),'median',np.median(c,0),'p10',np.percentile(c,10,0),'p90',np.percentile(c,90,0))
