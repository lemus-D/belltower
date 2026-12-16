import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/clk')
import numpy as np, json
from load import load_v4, read_ply
from render_close import render, FACE_AZ
from PIL import Image
O='C:/Colmap/belltower_proj/final/clean_mesh_work/v5/'
X,C,F=read_ply(O+'part_clocks_local.ply'); X=X.astype(np.float32)
d=json.load(open(O+'regions.json'))['clocks']
def view(Y,Cc,FF,k,hw,W,elev=0):
    c=d[k]; f=(0 if c['face']['axis']=='x' else 1, c['face']['sign'])
    col,gry,dep=render(Y,Cc,FF,FACE_AZ[f],elev,c['centre_local'],hw,hw,W,dens=40)
    return col[:,::-1].copy(), gry[:,::-1].copy()      # renderer is mirrored (right=-ax is the true right)
nf=len(F)//4
Fs=F[:nf]
col,gry=view(X,C,Fs,0,0.26,1000)
Image.fromarray(np.concatenate([col,gry],1)).save(O+'part_clocks_preview_closeup.png')
import sys
if len(sys.argv)>1 and sys.argv[1]=="solo": sys.exit()
Y,Cv,Fv=load_v4()
from build_clock import face_frames
keep=np.ones(len(Fv),bool); cen=Y[Fv].mean(1)
for c,r,u,n,face in face_frames():
    P=cen-c; keep&=~((np.abs(P@n)<0.03)&(np.hypot(P@r,P@u)<1.27*0.184))
Fv=Fv[keep]; print('cut',(~keep).sum(),'v4 faces')
nv=len(Y); Y2=np.concatenate([Y,X]); C2=np.concatenate([Cv,C]); F2=np.concatenate([Fv,F+nv])
rows=[]
for k in range(4):
    a,b=view(Y2,C2,F2,k,0.45,600)
    rows.append(a)
Image.fromarray(np.concatenate(rows,1)).save(O+'part_clocks_preview_in_v4.png')
