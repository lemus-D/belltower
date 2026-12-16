import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
Y,C,F=load()
def az(a,r,h,t=(0,0,0),fov=40,W=700,H=900,name='x',sel=None):
    a=np.radians(a); render(Y,C,F,(r*np.cos(a),r*np.sin(a),h),t,fov,W,H,name+'.png',sel,maxpts=15_000_000)
az(45,3.0,-0.1,(0,0,3.0),55,name='below_corner')          # from below at corner
az(45,5,9,(0,0,2.5),35,name='above45_corner')             # 45 deg above
az(0,7,0.5,(0,0,3.1),42,name='face_wide')
az(45,7,0.5,(0,0,3.1),42,name='corner_wide')
az(30,1.8,5.3,(0,0,5.4),40,name='spire_close',sel=Y[:,2]>4.4)
az(30,1.6,8,(0,0,5.0),40,name='top_down',sel=Y[:,2]>3.4)
az(10,2.2,4.0,(0,0,4.0),40,name='belfry_close',sel=(Y[:,2]>3.2)&(Y[:,2]<5))
az(20,1.8,0.2,(0,0,0.5),55,name='arcade_close',sel=Y[:,2]<1.3)
