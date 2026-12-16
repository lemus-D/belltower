import numpy as np, json
d=np.load('loc.npz'); Y=d['Y'].astype(np.float64);C=d['C'];F=d['F']
reg=json.load(open('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/regions.json'))['clocks']
k=1  # -x face; outward = -x
ce=np.array(reg[k]['centre_local']); print(ce, reg[k].keys())
for off in [(0,0),(0.08,0),(0,0.1),(0.15,0.0)]:
    # ray along x at y=ce.y+off[0], z=ce.z+off[1]
    o=np.array([-1.0,ce[1]+off[0],ce[2]+off[1]]); dr=np.array([1.0,0,0])
    A=Y[F[:,0]];B=Y[F[:,1]];Cc=Y[F[:,2]]
    m=(np.minimum(np.minimum(A[:,1],B[:,1]),Cc[:,1])<=o[1]+1e-9)&(np.maximum(np.maximum(A[:,1],B[:,1]),Cc[:,1])>=o[1]-1e-9)&(np.minimum(np.minimum(A[:,2],B[:,2]),Cc[:,2])<=o[2]+1e-9)&(np.maximum(np.maximum(A[:,2],B[:,2]),Cc[:,2])>=o[2]-1e-9)
    idx=np.nonzero(m)[0]; a=A[idx];b=B[idx];c=Cc[idx]
    e1=b-a;e2=c-a;h=np.cross(dr,e2);det=(e1*h).sum(1);ok=np.abs(det)>1e-14
    f=1/np.where(ok,det,1);s=o-a;u=f*(s*h).sum(1);q=np.cross(s,e1);v=f*(q@dr);t=f*(e2*q).sum(1)
    hit=ok&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)
    ts=t[hit]; ii=idx[hit]; o_=np.argsort(ts)
    print('off',off,[(round(float(x-1),4) ,tuple(C[F[i][0]]), 'n_x%.2f'%(np.cross(e1[j],e2[j])[0]/np.linalg.norm(np.cross(e1[j],e2[j])))) for x,i,j in zip(ts[o_],ii[o_],np.nonzero(hit)[0][o_])][:12])
