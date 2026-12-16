import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5")
import numpy as np, load
X,C,F=load.read_ply('../v5_step3.ply'); Y=load.to_local(X).astype(np.float64); F=F.astype(np.int64)
def ray_y(x,z):
    A=Y[F[:,0]][:,[0,2]];B=Y[F[:,1]][:,[0,2]];Cc=Y[F[:,2]][:,[0,2]]
    p=np.array([x,z])
    def cr(a,b,c): return (b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    pp=np.broadcast_to(p,A.shape)
    d1=cr(A,B,pp);d2=cr(B,Cc,pp);d3=cr(Cc,A,pp)
    ins=((d1>=0)&(d2>=0)&(d3>=0))|((d1<=0)&(d2<=0)&(d3<=0))
    idx=np.nonzero(ins)[0]
    out=[]
    for i in idx:
        P0,P1,P2=Y[F[i]]; n=np.cross(P1-P0,P2-P0)
        if abs(n[1])<1e-12: continue
        y=P0[1]-(n[0]*(x-P0[0])+n[2]*(z-P0[2]))/n[1]
        out.append((round(y,5),i,np.round(n/np.linalg.norm(n),2).tolist(),C[F[i]].tolist()))
    return sorted(out)
for (x,z) in [(0.27,0.3),(0.27,0.35),(0.45,0.3)]:
    print(x,z)
    for o in ray_y(x,z): print('  ',o[0],o[1],o[2],o[3][0])
