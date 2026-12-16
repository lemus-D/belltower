import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
Y,C,F=load_v4()
# depth maps of shaft faces for opening detection
for key,az in FACE_AZ.items():
    c,g,d=render(Y,C,F,az,0,(0,0,2.4),0.36,1.5,360,dens=14)
    np.save('t4_depth_%d_%d.npy'%key,d)
    saveimg('t4_face_%d_%d.png'%key,c,g)
    print(key,np.nanmedian(d))
