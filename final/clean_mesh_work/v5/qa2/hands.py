import numpy as np
from PIL import Image
for k in range(4):
    im=np.array(Image.open('clock%d.png'%k)).astype(int); H,W,_=im.shape
    ys,xs=np.mgrid[0:H,0:W]; cx=cy=250  # centre pixel (hw=.3 -> 500px)
    r=np.hypot(xs-cx,ys-cy)*0.6/500
    dark=(im.max(2)<70)
    ang=(np.degrees(np.arctan2(xs-cx,-(ys-cy)))%360)
    out=[]
    for lo,hi in [(0.03,0.075),(0.10,0.15)]:
        m=dark&(r>lo)&(r<hi); h=np.histogram(ang[m],bins=72,range=(0,360))[0]; 
        pk=np.argsort(-h)[:3]; out.append([(int(p*5+2.5),int(h[p])) for p in sorted(pk)])
    # minute hand: centroid of dark pixels with r in 0.12-0.16 within +-20deg of 60
    m=dark&(r>0.09)&(r<0.16)&(np.abs(((ang-60+180)%360)-180)<25); a=np.degrees(np.arctan2((xs[m]-cx).mean(),-(ys[m]-cy).mean()))
    m2=dark&(r>0.06)&(r<0.105)&(np.abs(((ang-305+180)%360)-180)<25); a2=np.degrees(np.arctan2((xs[m2]-cx).mean(),-(ys[m2]-cy).mean()))%360
    print('clock',k,'minute-hand mean angle %.1f deg (60=on the 2)'%a,' hour-hand mean angle %.1f (305=10:10)'%a2)
