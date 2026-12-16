"""v4 stage 6: takes the v3 mesh (v3/cache/s5.npz, tower frame), strips the parametric top, and applies the v4 fixes:
  belfry: regular arched recesses (3 per face) with flat dark back panels, belfry smoothing
  arcade: clutter removal in the loggia, holes closed, door flattened, consistent vault colour, ground plate colour
  roof deck / balustrade: rim smoothing, limestone colouring, slab tone
  colour: per-face tone balance (whole tower), corner blending
  top: rebuilt parametric top (v4/top.py) welded on the cut loop
Run: python -P -E s6_fix.py"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *; from meshlib import *
import scipy.sparse as sp
from scipy.spatial import cKDTree
from top import build_top
ZB=4.545
T0=time.time()
def log(*a): print('[%5.0fs]'%(time.time()-T0),*a,flush=True)
d=np.load('../v3/cache/s5.npz'); Y,C,F=d['Y'].astype(np.float32),d['C'].copy(),d['F'].astype(np.int32)
keep=(Y[F,2]<ZB-1e-6).any(1); Y,C,F,_=compact(Y,C,F,keep)
log('lower mesh',len(Y),len(F))
lum=lambda c:c.astype(np.float32)@np.array([0.3,0.55,0.15],np.float32)
FACES=[(0,1),(0,-1),(1,1),(1,-1)]
def smooth_ss(a,b,x):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)

# ======================================================================== BELFRY OPENINGS
# measured from the mesh (depth profile / dark-vertex extents) and ref9/ref7 proportions
BF=dict(wall={(0,1):0.331,(0,-1):0.321,(1,1):0.318,(1,-1):0.331},
        tc={(0,1):-0.009,(0,-1):-0.009,(1,1):0.0075,(1,-1):0.0035},
        zb=3.905,arch_top=4.285,arch_hw=0.088,side_top=4.195,side_hw=0.040,side_off=0.217,recess=0.050)
def sdf_open(t,z,tc,kind):
    if kind=='arch':
        hw=BF['arch_hw']; zs=BF['arch_top']-hw
        dx=np.abs(t-tc)-hw
        return np.where(z<=zs,np.maximum(dx,BF['zb']-z),np.hypot(t-tc,z-zs)-hw)
    hw=BF['side_hw']; c=tc+(-BF['side_off'] if kind=='L' else BF['side_off'])
    return np.maximum(np.abs(t-c)-hw,np.maximum(BF['zb']-z,z-BF['side_top']))
def belfry_sdf(Yv,ax,sg):
    t=1-ax; tc=BF['tc'][(ax,sg)]
    tt=Yv[:,t]; z=Yv[:,2]
    s=np.minimum(np.minimum(sdf_open(tt,z,tc,'arch'),sdf_open(tt,z,tc,'L')),sdf_open(tt,z,tc,'R'))
    inslab=(Yv[:,ax]*sg>0.15)&(Yv[:,ax]*sg<BF['wall'][(ax,sg)]+0.04)&(z>3.8)&(z<4.45)
    return np.where(inslab,s,9.0)
def refine(Y,C,F,sel_fn,name):
    """split edges selected by sel_fn(mid,L) ; colours = mean of parents"""
    rec={}
    def selfn(L,ua,ub,Yv):
        sel=sel_fn((Yv[ua]+Yv[ub])/2,L); rec['a']=ua[sel]; rec['b']=ub[sel]; return sel
    nv=len(Y); Y2,F2=split_edges(Y,F,selfn,needs_ids=True)
    Cn=((C[rec['a']].astype(np.float32)+C[rec['b']].astype(np.float32))/2).astype(np.uint8)
    log(name,'refined: +',len(Y2)-nv,'verts'); return Y2,np.concatenate([C,Cn]),F2
def op_belfry(Y,C,F):
    for _ in range(2):
        def sel(mid,L):
            m=np.zeros(len(L),bool)
            for ax,sg in FACES: m|=(np.abs(belfry_sdf(mid,ax,sg))<0.012)
            return m&(L>0.0042)
        Y,C,F=refine(Y,C,F,sel,'belfry outline')
    Cf=C.astype(np.float32)
    rng=np.random.default_rng(5)
    for ax,sg in FACES:
        sd=belfry_sdf(Y,ax,sg); inside=sd<-0.0012
        wall=BF['wall'][(ax,sg)]
        Y[inside,ax]=sg*(wall-BF['recess'])
        # dark panel colour: gradient top->bottom + faint noise
        z=Y[:,2]; g=np.clip((z-BF['zb'])/(BF['arch_top']-BF['zb']),0,1)
        base=np.array([30,28,28])[None]+g[:,None]*np.array([30,24,18])[None]
        Cf[inside]=base[inside]+rng.normal(0,2.5,(inside.sum(),1))
        edge=(sd>=-0.0012)&(sd<0.0080)   # reveal walls are dark too (the reveal is 5 cm deep, vertices outside the outline carry the moulding colour)
        w=(1-smooth_ss(0.0020,0.0080,sd))[edge]*0.92
        Cf[edge]=Cf[edge]*(1-w[:,None])+np.array([40,36,34])[None]*w[:,None]
        log('belfry face',ax,sg,'opening verts',int(inside.sum()))
    return Y,np.clip(Cf,0,255).astype(np.uint8),F,{k:None for k in ()}
Y,C,F,_=op_belfry(Y,C,F)

# ---------- helpers
def bilateral(Y,F,lam,its,SIG=0.03):
    nv=len(Y); ei,ej=adjacency(F,nv)
    for it in range(its):
        N=vertex_normals(Y,F)
        dd=np.zeros(len(ei),np.float32); cs=np.zeros(len(ei),np.float32)
        for k in range(3): dd+=(Y[ej,k]-Y[ei,k])*N[ei,k]; cs+=N[ei,k]*N[ej,k]
        w=np.exp(-(1-cs)/SIG).astype(np.float32)
        num=np.bincount(ei,weights=w*dd,minlength=nv); den=np.bincount(ei,weights=w,minlength=nv)+1e-9
        Y=(Y+(lam*(num/den)).astype(np.float32)[:,None]*N).astype(np.float32)
    return Y
def colour_smooth(C,F,mask,its,sig=60.0):
    nv=len(C); ei,ej=adjacency(F,nv); Cc=C.astype(np.float32)
    for _ in range(its):
        diff=np.abs(Cc[ei]-Cc[ej]).sum(1); w=np.exp(-(diff/sig)**2).astype(np.float32)
        acc=np.stack([np.bincount(ei,weights=w*Cc[ej,k],minlength=nv) for k in range(3)],1); den=np.bincount(ei,weights=w,minlength=nv)
        Cn=(Cc+acc)/(1+den[:,None]); Cc=np.where(mask[:,None],Cn,Cc)
    return np.clip(Cc,0,255).astype(np.uint8)
def fill_small_loops(Y,C,F,maxlen,maxper,name):
    loops=boundary_loops(F,len(Y)); tris=[]; n=0
    for l in loops:
        P=Y[l]; per=np.linalg.norm(P-np.roll(P,1,0),axis=1).sum()
        if len(l)>=3 and len(l)<=maxlen and per<maxper: tris+=fill_loop(Y,l); n+=1
    if tris: F=np.concatenate([F,np.array(tris,np.int32)])
    log(name,'filled',n,'loops of',len(loops),'(',len(tris),'tris )'); return F
def clean_components(Y,C,F,frac=0.0005):
    n,lab=components(F,len(Y)); cnt=np.bincount(lab[F[:,0]],minlength=n); big=np.nonzero(cnt>frac*len(F))[0]
    Y,C,F,_=compact(Y,C,F,np.isin(lab[F[:,0]],big)); log('components',n,'kept',len(big)); return Y,C,F
def face_of(Yv):
    """dominant face id (0..3 -> FACES order) of points"""
    ax=(np.abs(Yv[:,1])>np.abs(Yv[:,0])).astype(int); sg=np.where(Yv[np.arange(len(Yv)),ax]>0,1,-1)
    return ax,sg

# ---------- belfry: stray vertices deeper than the recess panels (bell blobs etc.)
z=Y[:,2]; ax_,sg_=face_of(Y); t_=np.where(ax_==0,Y[:,1],Y[:,0]); s_=np.maximum(np.abs(Y[:,0]),np.abs(Y[:,1]))
wallv=np.array([BF['wall'][(a,g)] for a,g in zip(ax_[:1],sg_[:1])])  # placeholder
wl=np.zeros(len(Y),np.float32)
for a,g in FACES: wl[(ax_==a)&(sg_==g)]=BF['wall'][(a,g)]
deep=(z>3.85)&(z<4.45)&(np.abs(t_)<0.30)&(s_<wl-BF['recess']-0.0035)&(s_>0.15)
F=F[~deep[F].any(1)]; Y,C,F,_=compact(Y,C,F); log('belfry debris verts removed',int(deep.sum()))
F=fill_small_loops(Y,C,F,60,0.35,'belfry debris')

# ======================================================================== ARCADE
# --- centre door: a clean rectangular recessed panel in the shaft wall (bay centre at the face axis)
DOOR=dict(hw=0.064,zb=-0.052,zt=0.262)
def door_sdf(Yv,ax,sg):
    t=1-ax; tt=Yv[:,t]; z=Yv[:,2]
    s=np.maximum(np.abs(tt)-DOOR['hw'],np.maximum(DOOR['zb']-z,z-DOOR['zt']))
    ins=(Yv[:,ax]*sg>0.22)&(Yv[:,ax]*sg<0.43)&(z>-0.12)&(z<0.40)
    return np.where(ins,s,9.0)
for _ in range(2):
    def sel(mid,L):
        m=np.zeros(len(L),bool)
        for ax,sg in FACES: m|=(np.abs(door_sdf(mid,ax,sg))<0.010)
        return m&(L>0.0042)
    Y,C,F=refine(Y,C,F,sel,'door outline')
Cf=C.astype(np.float32); rng=np.random.default_rng(11)
for ax,sg in FACES:
    sd=door_sdf(Y,ax,sg); inside=sd<-0.0015
    # wall plane = median of the shaft-wall coordinate in a ring around the panel, panel recessed 12 mm
    ring_=(sd>0.012)&(sd<0.05)&(Y[:,ax]*sg>0.30)&(Y[:,ax]*sg<0.40)
    pl=float(np.median(Y[ring_,ax]*sg)) if ring_.sum()>20 else 0.345
    Y[inside,ax]=sg*(pl-0.012)
    base=np.median(Cf[inside],axis=0) if inside.sum()>10 else np.array([84,70,60])
    base=np.clip(base*0.55+np.array([70,56,46])*0.45,0,255)
    Cf[inside]=base[None]+rng.normal(0,3,(inside.sum(),1))
    edge=(sd>=-0.0015)&(sd<0.004); Cf[edge]=Cf[edge]*0.6+np.array([50,40,34])*0.4
    log('door',ax,sg,'plane %.3f'%pl,'panel verts',int(inside.sum()))
C=np.clip(Cf,0,255).astype(np.uint8)

# --- loggia clutter: lanterns hanging from the vault, floor stubs, the bollard: everything between the floor and the vault inside the
#     free space of the loggia (and inside the arch openings) is removed, the holes are closed.
Q=Y[F]; cen=Q.mean(1); cheb=np.maximum(np.abs(cen[:,0]),np.abs(cen[:,1]))
axc,sgc=face_of(cen); tc_=np.where(axc==0,cen[:,1],cen[:,0])
inopen=np.zeros(len(F),bool)
for lo,hi in ((-0.596,-0.37),(-0.13,0.13),(0.37,0.596)): inopen|=(tc_>lo+0.020)&(tc_<hi-0.020)
band=(cen[:,2]>-0.02)&(cen[:,2]<0.445)
kill=band&(((cheb>0.375)&(cheb<0.62))|(inopen&(cheb>0.375)&(cheb<0.70)))
log('loggia clutter faces',int(kill.sum()))
F=F[~kill]; Y,C,F,_=compact(Y,C,F)
Y,C,F=clean_components(Y,C,F)

import triangle as tr
from shapely.geometry import Polygon, Point
def orient_to_loops(T,loop):
    D=set((loop[i],loop[(i+1)%len(loop)]) for i in range(len(loop))); fw=bw=0
    for t in T:
        for k in range(3):
            e=(int(t[k]),int(t[(k+1)%3])); fw+=(e[1],e[0]) in D; bw+=e in D
    return T if fw>=bw else T[:,::-1]
def fill_planar(Yv,l):
    Pl=Yv[l].astype(np.float64); c=Pl.mean(0); u,sv,vt=np.linalg.svd(Pl-c); ex_,ey_=vt[0],vt[1]
    q=np.c_[(Pl-c)@ex_,(Pl-c)@ey_]; n=len(l)
    try:
        poly=Polygon(q)
        if not poly.is_valid or sv[2]>0.12*sv[1]: raise ValueError
        sg=np.array([[i,(i+1)%n] for i in range(n)])
        r=tr.triangulate(dict(vertices=q,segments=sg),'p')
        if len(r['vertices'])!=n: raise ValueError
        T=np.array(l)[r['triangles']]
        cc=q[r['triangles']].mean(1); inside=np.array([poly.contains(Point(p)) for p in cc]); T=T[inside]
        return orient_to_loops(T,list(l)),True
    except Exception:
        return np.array(fill_loop(Yv,l),np.int64),False
def fill_loops(Y,F,maxper,skip_z=None,name=''):
    loops=boundary_loops(F,len(Y)); tris=[]; npl=nel=0; left=[]
    for l in loops:
        P=Y[l]; per=np.linalg.norm(P-np.roll(P,1,0),axis=1).sum()
        if len(l)<3: continue
        if skip_z is not None and abs(float(P[:,2].mean())-skip_z)<0.01 and len(l)>200: continue
        if per>maxper: left.append((len(l),round(float(per),2),P.mean(0).round(2).tolist())); continue
        T,pl=fill_planar(Y,l); tris+=[tuple(t) for t in T]; npl+=pl; nel+=(not pl)
    if tris: F=np.concatenate([F,np.array(tris,np.int32)])
    log(name,'loops filled planar',npl,'ear-clip',nel,'| left open',left[:12]); return F
# yellow bollard / bright debris at the door foot
yel=(C[:,0]>140)&(C[:,1]>110)&(C[:,2]<80)&(C[:,0]>C[:,2]+70)&(Y[:,2]<4.4)
log('yellow verts',int(yel.sum()))
F=fill_loops(Y,F,0.85,skip_z=ZB,name='holes')
Y,C,F=clean_components(Y,C,F)
np.savez('cache/s6b.npz',Y=Y,C=C,F=F)
ui,uj,cnt=undirected(F,len(Y)); log('s6b saved',len(Y),len(F),'nonmanifold',int((cnt>2).sum()),'boundary edges',int((cnt==1).sum()))

# ======================================================================== GEOMETRY SMOOTHING (belfry stage, deck rim, ground plate)
h=Y[:,2]; cheb=np.maximum(np.abs(Y[:,0]),np.abs(Y[:,1]))
lam=np.zeros(len(Y),np.float32)
bf=smooth_ss(3.80,3.88,h)*(1-smooth_ss(4.50,4.53,h))*(cheb>0.2)       # belfry stage (the cut loop at the top stays put)
sdmin=np.full(len(Y),9.0,np.float32)
for ax,sg in FACES: sdmin=np.minimum(sdmin,np.abs(belfry_sdf(Y,ax,sg)))
bf*=smooth_ss(0.004,0.016,sdmin)   # do not touch the opening outlines
lam=np.maximum(lam,0.25*bf)
rim=smooth_ss(0.86,0.93,h)*(1-smooth_ss(1.22,1.32,h))*(cheb>0.60)     # roof-deck rim / balustrade of the arcade
lam=np.maximum(lam,0.45*rim)
gp=(h<0.02)*(cheb>0.45)                                               # ground plate / steps
lam=np.maximum(lam,0.35*gp)
ceil_=(h>0.40)&(h<0.62)&(cheb>0.372)&(cheb<0.72)                       # loggia vault: melt the lantern stumps
lam=np.maximum(lam,0.6*ceil_)
lam[(np.abs(h-0.93)<0.004)&(cheb>0.36)&(cheb<0.60)]=0                 # flat deck stays flat
lam[h>ZB-0.015]=0
log('smoothing: belfry verts',int((bf>0.5).sum()),'rim',int((rim>0.5).sum()),'plate',int(gp.sum()))
Y=bilateral(Y,F,lam,12)
log('smoothing done')
# pilasters / corner piers of the belfry: flat fronts at the measured wall plane
for ax,sg in FACES:
    t=1-ax; tc=BF['tc'][(ax,sg)]; wall=BF['wall'][(ax,sg)]
    p=np.abs(Y[:,t]-tc); sv=Y[:,ax]*sg
    m=np.maximum(smooth_ss(0.104,0.110,p)*(1-smooth_ss(0.170,0.176,p)), smooth_ss(0.258,0.264,p)*(1-smooth_ss(0.322,0.330,p)))
    m*=smooth_ss(3.915,3.945,Y[:,2])*(1-smooth_ss(4.34,4.38,Y[:,2]))
    m*=1-smooth_ss(0.012,0.030,np.abs(sv-wall))
    Y[:,ax]=sg*(sv+0.92*m*(wall-sv))
    log('pilaster snap',ax,sg,int((m>0.5).sum()))
# balustrade rail: straight outer edge (square, per-face plane) ; shaft base: straight wall down to the deck
for ax,sg in FACES:
    t=1-ax; sv=Y[:,ax]*sg
    ring_=(Y[:,2]>0.885)&(Y[:,2]<0.935)&(np.abs(Y[:,t])<0.6)&(sv>0.69)&(sv<0.745)
    P=float(np.median(sv[ring_]))
    wz=smooth_ss(0.875,0.895,Y[:,2])*(1-smooth_ss(0.932,0.9335,Y[:,2])*0)
    m=wz*(1-smooth_ss(0.012,0.03,np.abs(sv-P)))*(np.abs(Y[:,t])<0.80)
    sv=sv+0.9*m*(P-sv)
    ov=(Y[:,2]>0.85)&(sv>P)&(sv<0.80)&(np.abs(Y[:,t])<0.80); sv=np.where(ov,np.minimum(sv,P+0.004),sv)   # lumps standing proud of the rail face
    Y[:,ax]=sg*sv
    wl=Y[:,2]>0.0
    # shaft wall plane from the clean part of the wall
    cl=(Y[:,2]>1.25)&(Y[:,2]<1.8)&(np.abs(Y[:,t])<0.28)&(sv>0.32)&(sv<0.37)
    Pw=float(np.median(sv[cl]))
    zs=(Y[:,2]>0.925)&(Y[:,2]<1.16)&(np.abs(Y[:,t])<0.40)&(sv>0.31)&(sv<0.42)
    mw=zs*(1-smooth_ss(0.03,0.06,np.abs(sv-Pw)))*(1-smooth_ss(1.06,1.16,Y[:,2]))
    sv2=Y[:,ax]*sg; Y[:,ax]=sg*(sv2+1.0*mw*(Pw-sv2))
    log('rim/shaft-base snap face',ax,sg,'rail plane %.3f'%P,'wall plane %.3f'%Pw,int((m>0.5).sum()),int((mw>0.5).sum()))
np.savez('cache/s6c.npz',Y=Y,C=C,F=F)

# ======================================================================== COLOUR
h=Y[:,2]; cheb=np.maximum(np.abs(Y[:,0]),np.abs(Y[:,1])); N=vertex_normals(Y,F)
STONE=np.array([176,168,154],np.float32)
Cf=C.astype(np.float32)
# --- loggia vault: one consistent greenish tile colour with a faint low-frequency mottling
vault=(h>0.40)&(h<0.62)&(cheb>0.372)&(cheb<0.72)&(N[:,2]<-0.3)
tealish=vault&(Cf[:,2]>Cf[:,0]+6)
vcol=np.median(Cf[tealish],axis=0) if tealish.sum()>200 else np.array([52,98,92],np.float32)
vcol=np.clip(vcol*0.55+np.array([84,124,112])*0.45,0,255)
mott=1+0.07*np.sin(37*Y[:,0]+2)*np.sin(31*Y[:,1]+1)+0.05*np.sin(53*(Y[:,0]+Y[:,1]))
Cf[vault]=(vcol[None]*mott[vault,None])
log('vault verts',int(vault.sum()),'colour',vcol.round(0))
# --- ground plate / steps: remove the blotchy patches (edge-preserving smoothing, several passes)
gp=(h<0.0)&(cheb>0.45)&(N[:,2]>0.6)
C1=colour_smooth(np.clip(Cf,0,255).astype(np.uint8),F,gp,8,sig=90.0); Cf=C1.astype(np.float32)
# --- roof deck rim / balustrade: top-facing surfaces limestone, bluish/dark blotches pulled towards stone
rimz=(h>0.90)&(h<1.32)&(cheb>0.60)
topf=rimz&(N[:,2]>0.55)&(h>0.95)
Cf[topf]=Cf[topf]*0.35+STONE[None]*0.65
blue=rimz&(Cf[:,2]>Cf[:,0]-2)
Cf[blue]=Cf[blue]*0.5+(lum(Cf[blue])[:,None]*np.array([1.05,1.0,0.93])[None])*0.5
C2=colour_smooth(np.clip(Cf,0,255).astype(np.uint8),F,rimz,2,sig=45.0); Cf=C2.astype(np.float32)
# deck slab tone (large-scale slabs, 0.17 units)
deck=(np.abs(h-0.93)<0.004)&(cheb>0.36)&(cheb<0.70)
cell=(np.floor(Y[:,0]/0.17).astype(int)*73856093^np.floor(Y[:,1]/0.17).astype(int)*19349663)%1000/1000.0
jx=np.abs(((Y[:,0]/0.17)%1.0)-0.5); jy=np.abs(((Y[:,1]/0.17)%1.0)-0.5); joint=np.maximum(smooth_ss(0.45,0.5,jx),smooth_ss(0.45,0.5,jy))
Cf[deck]=STONE[None]*(0.965+0.07*cell[deck,None])*(1-0.035*joint[deck,None])
# --- shaft corner edges: the white streak comes from sky-contaminated vertices on the corner edge -> take the colour of the nearby wall
cmin=np.minimum(np.abs(Y[:,0]),np.abs(Y[:,1]))
strip=(h>0.95)&(h<3.80)&(cmin>0.322)&(cheb<0.375)
if strip.sum():
    ref=(h>0.95)&(h<3.80)&(cheb<0.375)&(cmin<0.30)&(cheb>0.30)
    tr_=cKDTree(Y[ref][:,[2]]*np.array([[1.0]])); 
    # nearest reference vertices in (height, along-edge) -> median colour of 12 neighbours, per strip vertex
    Pref=np.c_[Y[ref][:,2]*6,np.where(np.abs(Y[ref][:,0])>np.abs(Y[ref][:,1]),Y[ref][:,1],Y[ref][:,0])*6,np.sign(Y[ref][:,0])*np.sign(Y[ref][:,1])*3]
    Pst=np.c_[Y[strip][:,2]*6,np.where(np.abs(Y[strip][:,0])>np.abs(Y[strip][:,1]),Y[strip][:,1],Y[strip][:,0])*6,np.sign(Y[strip][:,0])*np.sign(Y[strip][:,1])*3]
    _,nn=cKDTree(Pref).query(Pst,k=12); Cref=Cf[ref]
    Cf[strip]=np.median(Cref[nn],axis=1)
    log('corner strip recoloured',int(strip.sum()))
# --- dark-yellow specks in the loggia (leftover of the bollard / lantern colours)
yl=(Y[:,2]<0.6)&(Y[:,2]>-0.2)&(cheb<0.78)&(Cf[:,2]<0.55*Cf[:,0])&(Cf[:,1]>0.6*Cf[:,0])&(Cf[:,0]>70)
Cf[yl]=lum(Cf[yl])[:,None]*np.array([1.0,0.93,0.86])[None]; log('yellow specks recoloured',int(yl.sum()))
# --- rail top: yellowish specks / dark crust on the balustrade top edge
rt=(h>0.895)&(h<0.935)&(cheb>0.62)
Cf[rt]=Cf[rt]*0.45+STONE[None]*0.55
# --- belfry / balustrade: bluish blotches -> warm limestone; light despeckle
bz=(h>3.76)&(h<4.55)&(cheb>0.2)
blue=bz&(Cf[:,2]>Cf[:,0]+3)&(lum(Cf)>60)
Cf[blue]=Cf[blue]*0.35+(lum(Cf[blue])[:,None]*np.array([1.05,1.0,0.92])[None])*0.65
dark_open=np.zeros(len(Y),bool)
for ax,sg in FACES: dark_open|=(np.abs(belfry_sdf(Y,ax,sg))<0.012)
C3=colour_smooth(np.clip(Cf,0,255).astype(np.uint8),F,bz&~dark_open,2,sig=40.0); Cf=C3.astype(np.float32)
# --- per-face tone balance for the three zones (shaft brick, arcade facade, belfry stage); soft face weights so there is no seam at the corners
ax_,sg_=face_of(Y)
def face_w(Yv,k=9.0):
    nrm=np.maximum(np.abs(Yv[:,0]),np.abs(Yv[:,1]))+1e-9
    w=np.stack([np.exp(k*np.clip(Yv[:,a]*g/nrm,0,None)) for a,g in FACES],1); return w/w.sum(1,keepdims=True)
Wf=face_w(Y)
CLK=np.array([(0.350,0.015,3.346),(-0.350,-0.003,3.365),(-0.024,0.357,3.371),(0.008,-0.348,3.367)],np.float32)
nclk=(np.linalg.norm(Y[:,None,:]-CLK[None],axis=2)<0.20).any(1)
open_wide=np.zeros(len(Y),bool)
for ax,sg in FACES: open_wide|=(np.abs(belfry_sdf(Y,ax,sg))<0.03)
zones={'shaft':((h>1.25)&(h<3.78)&(cheb>0.3)&(cheb<0.37),(1.35,1.5,3.62,3.76)),
       'arcade':((h>0.05)&(h<0.93)&(cheb>0.6),(0.0,0.12,0.88,0.97)),
       'belfry':((h>3.90)&(h<4.50)&(cheb>0.25),(3.78,3.9,4.45,4.54))}
gain=np.ones((len(Y),3),np.float32)
for name,(zm,(a0,a1,a2,a3)) in zones.items():
    prof=smooth_ss(a0,a1,h)*(1-smooth_ss(a2,a3,h))
    med=[]
    for k,(a,g) in enumerate(FACES):
        sel=zm&(Wf[:,k]>0.9)&(~nclk)&(lum(Cf)>(85 if name=='belfry' else 40))&(lum(Cf)<230)&~open_wide
        med.append(np.median(Cf[sel],axis=0))
    med=np.array(med); tgt=med.mean(0); gk=(tgt[None]/med)**0.9
    log('tone zone',name,'medians',med.round(0).tolist(),'gains',gk.round(3).tolist())
    gz=Wf@gk
    gain=gain*(1+(gz-1)*(prof*(~nclk)*(~(open_wide&(name=='belfry'))))[:,None])
Cf=Cf*gain
C=np.clip(Cf,0,255).astype(np.uint8)
np.savez('cache/s6d.npz',Y=Y,C=C,F=F)
log('colour done')

# ======================================================================== PARAMETRIC TOP, WELD, EXPORT
shaft_sel=zones['shaft'][0]&(~nclk)&(lum(Cf*gain if False else C.astype(np.float32))>40)
brick_med=np.median(C[shaft_sel].astype(np.float32),axis=0)
stone_sel=zones['belfry'][0]&~open_wide&(lum(C)>85)&(np.abs(Y[:,2]-4.2)<0.3)
stone_med=np.median(C[stone_sel].astype(np.float32),axis=0)
BRICKC=np.clip(brick_med*np.array([1.06,0.98,0.94]),0,255).astype(np.uint8)       # shaft brick, a touch warmer (sun-lit upper stage)
STONEC=np.clip(stone_med*np.array([1.28,1.24,1.12])+np.array([6,4,0]),0,255).astype(np.uint8)
log('top colours: brick',BRICKC.tolist(),'stone',STONEC.tolist())
lp=boundary_loops(F,len(Y)); lt=[l for l in lp if np.abs(Y[l][:,2]-ZB).max()<2e-3 and len(l)>200]
loop=max(split_pinches(max(lt,key=len)),key=len); Y[loop,2]=ZB; log('cut loop verts',len(loop))
Vt,Ct,Tt=build_top(Y[loop],C[loop],ZB,tuple(int(x) for x in STONEC),col_brick=tuple(int(x) for x in BRICKC))
L=len(loop)
# stone weathering on the top: low-frequency tonal variation + slight darkening toward the lower parts
topv=Vt[L:]; topc=Ct[L:].astype(np.float32)
stonelike=(np.abs(topc-STONEC[None].astype(np.float32)).max(1)<70)&(topv[:,2]<ZB+1.23)&(topc[:,0]-topc[:,2]>5)&~((topc[:,0]-topc[:,2]>38))
nz=(0.5+0.28*np.sin(41*topv[:,0]+1.3)*np.sin(37*topv[:,1]+0.4)+0.22*np.sin(29*topv[:,2]+0.9*topv[:,0]))
streak=np.clip(1-0.9*smooth_ss(0.0,0.6,ZB+0.62-topv[:,2]),0.0,1)
fac=(0.94+0.10*nz)*(1-0.05*streak)
topc[stonelike]*=fac[stonelike,None]
Ct=Ct.copy(); Ct[L:]=np.clip(topc,0,255).astype(np.uint8)
mp=np.concatenate([np.array(loop),np.arange(len(Vt)-L)+len(Y)])
Yall=np.concatenate([Y,Vt[L:]]); Call=np.concatenate([C,Ct[L:]]); Fall=np.concatenate([F,mp[Tt].astype(np.int32)])
Qa=Yall[Fall]; ara=np.linalg.norm(np.cross(Qa[:,1]-Qa[:,0],Qa[:,2]-Qa[:,0]),axis=1)/2
Fall=Fall[ara>1e-10]; log('after weld',len(Yall),len(Fall))
Fall=fill_loops(Yall,Fall,0.85,name='post-weld holes')   # holes opened by the shaft-base snap (collapsed corner triangles); the three big pier holes stay open
# zero-area (collinear) triangles left by the hole fills / snaps: collapse their shortest edge
for it in range(6):
    Qd=Yall[Fall].astype(np.float64); ard=np.linalg.norm(np.cross(Qd[:,1]-Qd[:,0],Qd[:,2]-Qd[:,0]),axis=1)/2
    dg=np.nonzero(ard<2e-9)[0]
    if len(dg)==0: break
    rep_=np.arange(len(Yall)); used_=set()
    for f_ in dg.tolist():
        tri=Fall[f_]; P=Yall[tri].astype(np.float64)
        L3=[np.linalg.norm(P[0]-P[1]),np.linalg.norm(P[1]-P[2]),np.linalg.norm(P[2]-P[0])]; k=int(np.argmin(L3))
        a_,b_=int(tri[k]),int(tri[(k+1)%3])
        if a_ in used_ or b_ in used_ or a_==b_: continue
        rep_[b_]=a_; used_.add(a_); used_.add(b_)
    Fall=rep_[Fall].astype(np.int32); Fall=Fall[(Fall[:,0]!=Fall[:,1])&(Fall[:,1]!=Fall[:,2])&(Fall[:,0]!=Fall[:,2])]
    log('collapsed degenerate faces pass',it,len(dg))
_,ui_=np.unique(np.sort(Fall,axis=1),axis=0,return_index=True); Fall=Fall[np.sort(ui_)]
# remove duplicate faces, then non-manifold edges: on every edge with >2 faces drop the most recently added (hole-fill) faces
_,ui_=np.unique(np.sort(Fall,axis=1),axis=0,return_index=True); log('duplicate faces',len(Fall)-len(ui_)); Fall=Fall[np.sort(ui_)]
for _ in range(8):
    nvv=len(Yall); ui,uj,cnt=undirected(Fall,nvv); bad=np.nonzero(cnt>2)[0]
    if len(bad)==0: break
    bk=ui[bad].astype(np.int64)*nvv+uj[bad]; ex_of=dict(zip(bk.tolist(),(cnt[bad]-2).tolist()))
    a_=np.minimum(Fall[:,[0,1,2]],Fall[:,[1,2,0]]).astype(np.int64); b_=np.maximum(Fall[:,[0,1,2]],Fall[:,[1,2,0]]).astype(np.int64)
    keys=a_*nvv+b_; rm=np.zeros(len(Fall),bool)
    for fi in range(len(Fall)-1,-1,-1) if False else []: pass
    hit=np.isin(keys,bk); fi_,ei_=np.nonzero(hit)
    o=np.argsort(-fi_,kind='stable'); fi_,ei_=fi_[o],ei_[o]
    for f_,e_ in zip(fi_.tolist(),ei_.tolist()):
        kk=int(keys[f_,e_])
        if ex_of.get(kk,0)>0 and not rm[f_]:
            rm[f_]=True
            for e2 in range(3):   # a removed face relieves all its edges
                k2=int(keys[f_,e2])
                if k2 in ex_of and ex_of[k2]>0: ex_of[k2]-=1
    log('nonmanifold edges',len(bad),'-> dropping faces',int(rm.sum())); Fall=Fall[~rm]
Yall,Call,Fall,_=compact(Yall,Call,Fall)
Yall,Call,Fall=clean_components(Yall,Call,Fall,0.0002)
ui,uj,cnt=undirected(Fall,len(Yall)); log('FINAL verts',len(Yall),'tris',len(Fall),'non-manifold',int((cnt>2).sum()),'boundary edges',int((cnt==1).sum()))
n,_=components(Fall,len(Yall)); log('components',n)
np.savez('cache/s6e.npz',Y=Yall,C=Call,F=Fall)
R,ce2=frame(); X=(Yall.astype(np.float64)@R+ce2).astype(np.float32)
write_ply(W+'bell_tower_mesh_clean_v4.ply',X,Call,Fall); log('written v4 ply')
