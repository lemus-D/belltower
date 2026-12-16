import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
import scipy.ndimage as ndi
Y,C,F=load_v4(); out={}
W_=600; hw=0.35; hh=0.35; cz=3.40; pix=2*hw/W_
for key,az in FACE_AZ.items():
    c,g,d=render(Y,C,F,az,0,(0,0,cz),hw,hh,W_,dens=16)
    ci=c.astype(int); mn=ci.min(2); mx=ci.max(2)
    white=(mn>150)&(mx-mn<45)
    white=ndi.binary_closing(white,iterations=4); white=ndi.binary_fill_holes(white)
    lab,n=ndi.label(white); k=np.argmax(np.bincount(lab.ravel())[1:])+1; m=lab==k
    ys,xs=np.nonzero(m)
    cx=(xs.min()+xs.max())/2; cy=(ys.min()+ys.max())/2; r=((xs.max()-xs.min())+(ys.max()-ys.min()))/4
    # refine with groove: pixels where depth deviates from plane
    pl=np.nanmedian(d[:40,:]) if False else np.nanmedian(d[(np.arange(W_)[None,:]<80)&np.isfinite(d)])
    dev=np.isfinite(d)&(np.abs(d-pl)>0.0025)
    jj,ii=np.mgrid[0:W_,0:W_]; rr=np.hypot(ii-cx,jj-cy)
    ring=dev&(rr>r*0.85)&(rr<r*1.2)
    A=np.c_[ii[ring],jj[ring],np.ones(ring.sum())]; b=ii[ring]**2+jj[ring]**2
    sol=np.linalg.lstsq(A,b,rcond=None)[0]; gcx,gcy=sol[0]/2,sol[1]/2; gr=np.sqrt(sol[2]+gcx**2+gcy**2)
    t=-hw+(gcx+0.5)*pix; z=cz+hh-(gcy+0.5)*pix; R=gr*pix
    print(key,'white c=(%.3f,%.3f) r=%.3f | groove c=(t %.3f,z %.3f) r=%.4f ringpx=%d plane=%.4f'%(-hw+(cx+.5)*pix,cz+hh-(cy+.5)*pix,r*pix,t,z,R,ring.sum(),pl))
    # depth of dial relative to plane (inside radius 0.8R)
    ins=np.isfinite(d)&(rr<gr*0.8); print('   dial depth rel plane: median %.4f p5 %.4f p95 %.4f'%(np.nanmedian(d[ins])-pl,*(np.nanpercentile(d[ins],[5,95])-pl)))
    out[str(key)]=dict(t=float(t),z=float(z),r=float(R),plane=float(pl))
json.dump(out,open('t7_clocks.json','w'),indent=1)
