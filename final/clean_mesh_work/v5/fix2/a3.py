import sys; sys.path.insert(0,"C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2")
from R import *
Y,C,F=load('../fix1/final_local.npz')
vt=(C[:,1]==146)&(C[:,0]==104)
sel=(Y[:,1]>0.55)&(abs(Y[:,0]-0.484)<0.12)&(Y[:,2]>0.40)&(Y[:,2]<0.55)
print('teal verts y hist'); h,e=np.histogram(Y[sel&vt,1],bins=np.arange(0.55,0.75,0.01)); print(list(zip(e[:-1].round(2),h)))
st=sel&~vt&(C[:,0]>180)&(C[:,2]>130)
h,e=np.histogram(Y[st,1],bins=np.arange(0.55,0.75,0.01)); print('stone',list(zip(e[:-1].round(2),h)))
# z of teal verts around
h,e=np.histogram(Y[sel&vt,2],bins=np.arange(0.40,0.56,0.01)); print('teal z',list(zip(e[:-1].round(2),h)))
