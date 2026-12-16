import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *
Y,C,F=load_v4(); z=Y[:,2]; out={}
for ax,sg in [(0,1),(0,-1),(1,1),(1,-1)]:
    t=Y[:,1-ax]; s=Y[:,ax]*sg
    zb=np.arange(1.1,3.75,0.05); zc=[];sm=[]
    for z0 in zb:
        m=(z>=z0)&(z<z0+0.05)&(np.abs(t)<0.28)&(s>0.30)&(s<0.37)
        # exclude opening/clock rows roughly: use mode
        if m.sum()>50:
            h,e=np.histogram(s[m],bins=np.arange(0.30,0.37,0.0008)); zc.append(z0+0.025); sm.append(e[h.argmax()]+0.0004)
    zc=np.array(zc); sm=np.array(sm); p=np.polyfit(zc,sm,1)
    for _ in range(3):
        r=sm-np.polyval(p,zc); k=np.abs(r)<2.5*np.std(r)+1e-4; p=np.polyfit(zc[k],sm[k],1)
    print(ax,sg,'s(z)=%.4f%+.5f*z'%(p[1],p[0]),' @z1.0=%.4f @z3.8=%.4f resid std %.4f'%(np.polyval(p,1.0),np.polyval(p,3.8),np.std(sm-np.polyval(p,zc))))
    out['%d_%d'%(ax,sg)]=dict(axis='xy'[ax],sign=sg,s0=float(p[1]),slope=float(p[0]))
json.dump(out,open('t9_planes.json','w'))
