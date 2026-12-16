import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np, json, lib
from PIL import Image
from scipy import ndimage as ndi
d=np.load('loc.npz'); Y=d['Y'].astype(np.float64);C=d['C'];F=d['F']
reg=json.load(open('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/regions.json'))['shaft_openings']
AZ={('y',1):0,('x',-1):90,('y',-1):180,('x',1):270}
W=360; hw=0.09; sc=2*hw/W   # 0.09 half window -> 0.5mm/px
rows=[]; ims=[]
cent=Y[F].mean(1)
for it in reg['items']:
    ax=it['face']['axis']; sg=it['face']['sign']; ce=np.array(it['centre_local'])
    m=np.all(np.abs(Y[F]-ce)<0.2,axis=2).any(1)
    az=AZ[(ax,sg)]
    col,g,dep=lib.view(Y,C,F[m],az,0,ce,hw,hw,W,ss=1,aoon=False)
    dd=dep.copy(); dd[~np.isfinite(dd)]=np.nan
    # rim reference: outside 0.04 half-width x 0.07 half-height (opening w .06 h .128)
    ys,xs=np.mgrid[0:dd.shape[0],0:dd.shape[1]]; X_=(xs-W/2+0.5)*sc; Z_=-(ys-W/2+0.5)*sc
    ring=(np.abs(X_)>0.045)&(np.abs(X_)<0.085)&(np.abs(Z_)<0.085)
    ring|=(np.abs(X_)<0.085)&(np.abs(Z_)>0.075)&(np.abs(Z_)<0.088)
    ref=np.nanmedian(dd[ring]); rec=(dd<ref-0.006)
    # restrict to central region
    cen=(np.abs(X_)<0.05)&(np.abs(Z_)<0.09); rec&=cen
    lab,n=ndi.label(rec); 
    if n==0: rows.append((it['face'],it['row'],it['face_t'],None)); ims.append(col); continue
    big=np.argmax(ndi.sum(rec,lab,range(1,n+1)))+1; r=lab==big
    yy,xx=np.nonzero(r); w=(xx.max()-xx.min()+1)*sc; h=(yy.max()-yy.min()+1)*sc; fill=r.sum()*sc*sc/(w*h)
    cx=(xx.mean()-W/2+0.5)*sc; cz=-(yy.mean()-W/2+0.5)*sc
    depth=ref-np.nanmedian(dd[r]); dstd=np.nanstd(dd[r])
    # edge crispness: fraction of bbox-perimeter px that are in mask
    rows.append(dict(face=f"{ax}{'+' if sg>0 else '-'}",row=it['row'],t=it['face_t'],w=round(w,4),h=round(h,4),fill=round(fill,3),cx=round(cx,4),cz=round(cz,4),depth=round(depth,4),dstd=round(dstd,4),nlab=n))
    ims.append(col)
for r in rows: print(r)
# montage: 6 per row
tiles=[np.array(Image.fromarray(i).resize((180,180))) for i in ims]
sheet=np.concatenate([np.concatenate(tiles[r*6:(r+1)*6],1) for r in range(4)],0)
Image.fromarray(sheet).save('openings_sheet.png'); Image.fromarray(ims[0]).save('opening0.png')
