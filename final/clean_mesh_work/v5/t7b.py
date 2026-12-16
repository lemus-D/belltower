import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
import scipy.ndimage as ndi
Y,C,F=load_v4(); out={}
W_=700; hw=0.35; hh=0.35; cz=3.40; pix=2*hw/W_
jj,ii=None,None
for key,az in FACE_AZ.items():
    c,g,d=render(Y,C,F,az,0,(0,0,cz),hw,hh,W_,dens=16)
    jj,ii=np.mgrid[0:d.shape[0],0:d.shape[1]]
    d2=np.where(np.isfinite(d),d,np.nanmedian(d)); ds=ndi.gaussian_filter(d2,1.5)
    gy,gx=np.gradient(ds); gm=np.hypot(gx,gy)/pix   # slope
    # seed circle from white area
    ci=c.astype(int); mn=ci.min(2); mx=ci.max(2); white=ndi.binary_fill_holes(ndi.binary_closing((mn>150)&(mx-mn<45),iterations=4))
    lab,n=ndi.label(white); m=lab==(np.argmax(np.bincount(lab.ravel())[1:])+1); ys,xs=np.nonzero(m)
    cx=(xs.min()+xs.max())/2; cy=(ys.min()+ys.max())/2; r=((xs.max()-xs.min())+(ys.max()-ys.min()))/4
    sel_all=gm>np.percentile(gm,92)
    for it in range(6):
        rr=np.hypot(ii-cx,jj-cy); band=sel_all&(rr>r*0.8)&(rr<r*1.25)
        A=np.c_[ii[band],jj[band],np.ones(band.sum())]; b=ii[band]**2+jj[band]**2
        s=np.linalg.lstsq(A,b,rcond=None)[0]; cx,cy=s[0]/2,s[1]/2; r=np.sqrt(s[2]+cx**2+cy**2)
    print(key,'c=(t %.4f z %.4f) r=%.4f n=%d'%(-hw+(cx+.5)*pix,cz+hh-(cy+.5)*pix,r*pix,band.sum()))
    out[str(key)]=dict(t=float(-hw+(cx+.5)*pix),z=float(cz+hh-(cy+.5)*pix),r=float(r*pix))
    ring=np.abs(np.hypot(ii-cx,jj-cy)-r)<3; print('   plane near ring outside: ',np.nanmedian(d[(np.hypot(ii-cx,jj-cy)>r*1.15)&(np.hypot(ii-cx,jj-cy)<r*1.35)]))
json.dump(out,open('t7_clocks.json','w'),indent=1)
