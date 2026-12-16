import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
Y,C,F=load()
from PIL import Image
def az(a,r,h,t,fov,W,H,name,sel=None,dens=4.0):
    a=np.radians(a); render(Y,C,F,(r*np.cos(a),r*np.sin(a),h),t,fov,W,H,name+'.png',sel,dens=dens,maxpts=25_000_000)
# underside
az(30,3.5,-2.5,(0,0,0),45,700,700,'underside')
# four faces
for k in range(4): az(90*k,8,1.0,(0,0,3.1),38,500,900,'face%d'%k,dens=3)
# shaft close, clocks
az(0,2.2,2.0,(0,0,2.0),35,700,800,'shaft_close',sel=(Y[:,2]>0.8)&(Y[:,2]<3.3),dens=4)
az(0,1.6,3.0,(0,0,3.3),35,700,800,'clock_close',sel=(Y[:,2]>2.6)&(Y[:,2]<4.0),dens=5)
az(45,2.2,5.0,(0,0,4.9),30,700,800,'cupola_close',sel=(Y[:,2]>4.3)&(Y[:,2]<5.5),dens=6)
az(15,3.0,10,(0,0,0.7),30,700,800,'deck_top',sel=(Y[:,2]<1.5),dens=4)
