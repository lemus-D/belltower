import numpy as np
c=np.load('C:/Colmap/belltower_proj/splat/results/tower3/views_train/cameras.npz')
M=c['norm_to_colmap'];centre=c['centre'];up=c['up'];T=float(c['h_hi']-c['h_lo']);hlo=float(c['h_lo']);rad=float(c['rad'])
d=open('C:/Colmap/belltower_proj/recon/dense/meshed-clean.ply','rb').read(4000)
e=d.index(b'end_header')+11
hdr=d[:e].decode(); nv=int([l for l in hdr.splitlines() if l.startswith('element vertex')][0].split()[2])
vt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])
V=np.fromfile('C:/Colmap/belltower_proj/recon/dense/meshed-clean.ply',vt,count=nv,offset=e)
X=np.stack([V['x'],V['y'],V['z']],1).astype(np.float64)
Mi=np.linalg.inv(M); X=(Mi[:3,:3]@X.T).T+Mi[:3,3]
Q=X-centre;h=Q@up;rr=np.linalg.norm(Q-np.outer(h,up),axis=1)
print('h',np.percentile(h,[0,1,50,99,100]),'hlo',hlo,'T',T)
edges=np.linspace(hlo-0.05*T,hlo+1.03*T,181)
for a,b in zip(edges[:-1],edges[1:]):
    m=(h>=a)&(h<b)
    if m.sum()>50: print(f'{(a-hlo)/T:.2f} n={m.sum()} r50={np.percentile(rr[m],50):.3f} r95={np.percentile(rr[m],95):.3f} r99={np.percentile(rr[m],99):.3f}')
from scipy.ndimage import maximum_filter1d
cen=[];cap=[]
for a,b in zip(edges[:-1],edges[1:]):
    m=(h>=a)&(h<b)
    cen.append((a+b)/2); cap.append(np.percentile(rr[m],99) if m.sum()>50 else 0.2)
cap=maximum_filter1d(np.array(cap),3)+0.004
np.savez('profile.npz',h=np.array(cen),cap=cap)
print(np.round(cap[::4],3))
