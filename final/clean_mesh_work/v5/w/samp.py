import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, load
X,C,F=load.read_ply(load.W+'bell_tower_mesh_clean_v4.ply')
Y=np.load('w/v4_local.npy')
def stat(name,m):
    c=C[m].astype(float); print(name,m.sum(),np.median(c,0).round(),c.mean(0).round(),c.std(0).round())
y=Y[:,1]; x=Y[:,0]; z=Y[:,2]
stat('brick panel',(y>0.7)&(abs(x)>0.19)&(abs(x)<0.22)&(z>0.1)&(z<0.4))
stat('brick panel2',(y>0.7)&(abs(x)>0.62)&(abs(x)<0.66)&(z>0.1)&(z<0.4))
stat('pilaster',(y>0.7)&(abs(x-0.269)<0.02)&(z>0.1)&(z<0.5))
stat('entabl',(y>0.7)&(abs(x)<0.6)&(z>0.60)&(z<0.66))
stat('cornice',(y>0.7)&(abs(x)<0.6)&(z>0.70)&(z<0.76))
stat('balust',(y>0.7)&(abs(x)<0.6)&(z>0.8)&(z<0.9))
stat('shaft low',(y>0.3)&(y<0.36)&(abs(x)<0.25)&(z>1.0)&(z<1.3))
stat('shaft mid',(y>0.3)&(y<0.36)&(abs(x)<0.25)&(z>2.0)&(z<2.3))
teal=(C[:,1].astype(int)-C[:,0]>30)&(C[:,2].astype(int)-C[:,0]>20)&(Y[:,2]>0.3)&(Y[:,2]<0.6)&(np.maximum(abs(Y[:,0]),abs(Y[:,1]))<0.7)
stat('teal',teal)
stat('door',(y>0.3)&(y<0.36)&(abs(x)<0.05)&(z>0.0)&(z<0.2))
stat('landing',(np.maximum(abs(x),abs(y))>0.8)&(np.maximum(abs(x),abs(y))<0.85)&(z<-0.07)&(z>-0.08))
