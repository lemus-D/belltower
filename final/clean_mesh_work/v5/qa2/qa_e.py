import numpy as np, colorsys
d=np.load('loc.npz'); Y=d['Y'];C=d['C'].astype(np.float64)/255;F=d['F']
R,G,B=C[:,0],C[:,1],C[:,2]; mx=C.max(1);mn=C.min(1); v=mx; s=np.where(mx>0,(mx-mn)/np.maximum(mx,1e-9),0)
h=np.zeros(len(C)); dlt=np.maximum(mx-mn,1e-9)
h=np.where(mx==R,((G-B)/dlt)%6,np.where(mx==G,(B-R)/dlt+2,(R-G)/dlt+4))*60
z=Y[:,2]; ch=np.maximum(abs(Y[:,0]),abs(Y[:,1]))
def reg(z,ch):
    r=np.full(len(z),'other',dtype=object)
    r[z<-0.1]='ground/steps (z<-0.1)'; r[(z>=-0.1)&(z<0.8)&(ch>0.8)]='steps/plaza'
    r[(z>=-0.1)&(z<0.8)&(ch<=0.8)]='arcade'; r[(z>=0.8)&(z<3.0)]='shaft lower'; r[(z>=3.0)&(z<3.8)]='clock stage'
    r[(z>=3.8)&(z<4.45)]='belfry'; r[(z>=4.45)&(z<4.65)]='belfry rail/cornice'; r[z>=4.65]='cupola/spire'; return r
rg=reg(z,ch)
teal=(h>150)&(h<210)&(s>0.12)&(v>0.15)
print('%-24s %8s %8s %6s %6s %6s %8s %8s'%('region','verts','meanRGB','','','','teal-ish','v<0.08'))
for n in ['ground/steps (z<-0.1)','steps/plaza','arcade','shaft lower','clock stage','belfry','belfry rail/cornice','cupola/spire']:
    m=rg==n; print('%-24s %8d  %s  teal %d (%.2f%%)  nearblack %d'%(n,m.sum(),(C[m].mean(0)*255).round(0),teal[m].sum(),100*teal[m].mean(),(v[m]<0.08).sum()))
# teal in arcade located
m=teal&(rg=='arcade'); 
if m.sum(): print('arcade teal verts',m.sum(),'mean pos',Y[m].mean(0).round(3),'z range',Y[m][:,2].min().round(2),Y[m][:,2].max().round(2))
# arcade soffit vault: region of arcade with z>0.3 and ch<0.7 - mean colour & std
for nm,mm in [('arcade vault/soffit (z .3-.8, ch<.74)',(rg=='arcade')&(z>0.3)&(ch<0.74)),('arcade floor (z<0.0)',(rg=='arcade')&(z<0.0))]:
    print(nm,mm.sum(),'mean',(C[mm].mean(0)*255).round(0),'std',(C[mm].std(0)*255).round(0))
# belfry teal/ cupola colours
for nm,mm in [('cupola slate',(z>4.9)),('belfry openings pockets',(z>3.9)&(z<4.45)&(ch<0.30))]:
    print(nm,mm.sum(),'mean',(C[mm].mean(0)*255).round(0),'std',(C[mm].std(0)*255).round(0))
# dark teal/teal blotch: face-level cluster size of teal verts in arcade
m=teal&(rg=='arcade'); print('teal arcade mean RGB',(C[m].mean(0)*255).round(0),'sat mean',s[m].mean().round(3),'hue mean',h[m].mean().round(0))
print('teal s>0.25:',(m&(s>0.25)).sum(),' s>0.35:',(m&(s>0.35)).sum())
print('xy bbox of teal',Y[m][:,:2].min(0).round(2),Y[m][:,:2].max(0).round(2))
# the remaining arcade colours: fraction by hue family
arc=rg=='arcade'
print('arcade verts hue<60 (warm/stone/brick):',((h<60)&arc).sum(),' 60-150 (greenish):',((h>=60)&(h<=150)&arc).sum(),'150-210:',((h>150)&(h<210)&arc).sum())
