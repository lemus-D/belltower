"""Parametric top of the Bell Tower (v3): cap at the rail top, brick drum, 12 Corinthian-ish columns, round entablature, slate cone with
collar and finial, four corner urns.  Everything is welded by shared vertices (no booleans): planar faces are triangulated with the
neighbouring parts' ring vertices as holes (constrained Delaunay, 'triangle').
Dimensions come from the reference photos (ref9, ref7) in units of the belfry width (0.69 tower units), anchored at the belfry cornice top
(h_c = 4.44) -- see README.  Coordinates: tower frame, z up, axis through (0,0)."""
import numpy as np, triangle as tr
from shapely.geometry import Polygon, Point

class B:
    """mesh builder"""
    def __init__(s): s.V=[]; s.C=[]; s.T=[]; s.n=0; s.fills=[]
    def fill(s,T): s.fills.append(np.asarray(T,np.int64).reshape(-1,3))
    def add(s,P,col):
        P=np.asarray(P,np.float32).reshape(-1,3); k=len(P)
        col=np.broadcast_to(np.asarray(col,np.uint8),(k,3)) if np.ndim(col)==1 else np.asarray(col,np.uint8)
        s.V.append(P); s.C.append(col); ids=np.arange(s.n,s.n+k); s.n+=k; return ids
    def tri(s,T): s.T.append(np.asarray(T,np.int64).reshape(-1,3))
    def out(s,L):
        V=np.concatenate(s.V); C=np.concatenate(s.C); T=np.concatenate(s.T)
        D=set(map(tuple,np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]).tolist())); D|={(i,(i+1)%L) for i in range(L)}
        outT=[T]
        for f in s.fills:
            E=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]).tolist()
            ok=sum((e[1],e[0]) in D for e in E); bad=sum(tuple(e) in D for e in E)
            if bad>ok: f=f[:,::-1]
            outT.append(f); print('  fill orient ok/bad',ok,bad,flush=True)
        return V,C,np.concatenate(outT)

def ring(cx,cy,z,r,n,phase=0.0,mod=None):
    a=phase+np.arange(n)*2*np.pi/n
    rr=r*np.ones(n) if mod is None else r*(1+mod(a))
    return np.c_[cx+rr*np.cos(a),cy+rr*np.sin(a),np.full(n,z)]

def strip(T,ra,rb,flip=False):
    """quad strip between two rings of equal length (ids); ra below/inside, rb above/outside ordering chosen by flip"""
    n=len(ra); t=[]
    for i in range(n):
        a0,a1,b0,b1=ra[i],ra[(i+1)%n],rb[i],rb[(i+1)%n]
        t+= [(a0,a1,b1),(a0,b1,b0)] if not flip else [(a0,b1,a1),(a0,b0,b1)]
    return t

def planar_with_holes(Vxy,rings_ids,hole_ids_list,steiner_area=None,z=None,normal_up=True,extra_pts=None):
    """CDT of region outside `rings_ids` (outer ring ids) minus holes. Vxy: function id->xy not needed; takes arrays.
    returns (Tglobal, new_xy) where new_xy are Steiner points (global ids assigned by caller starting at nid0)."""
    raise NotImplementedError

def cdt(P_all,outer,holes,area=None):
    """P_all: (N,2) coords indexed by global id (only referenced rows used). outer/holes: lists of ids (closed rings).
    returns triangles (global ids, Steiner ids = N..N+k-1) and steiner xy."""
    ids=list(outer)+[i for h in holes for i in h]
    loc={g:k for k,g in enumerate(ids)}
    V=P_all[ids].astype(np.float64)
    seg=[]; off=0
    for ring_ in [outer]+list(holes):
        m=len(ring_); seg+=[[off+i,off+(i+1)%m] for i in range(m)]; off+=m
    hpts=[]
    for h in holes:
        poly=Polygon(P_all[h]); hpts.append(list(poly.representative_point().coords)[0])
    d=dict(vertices=V,segments=np.array(seg))
    if hpts: d['holes']=np.array(hpts)
    r=tr.triangulate(d,'pY' if area is None else 'pYa%g'%area)
    Vn=r['vertices']; T=r['triangles']
    assert np.abs(Vn[:len(V)]-V).max()<1e-9
    ex=Vn[len(V):]
    gid=np.concatenate([np.array(ids),np.arange(len(ex))+len(P_all)])
    return gid[T],ex

def build_top(loop_xyz,loop_col,Z0,col_stone,seed=3,params=None,col_brick=(158,92,78)):
    """loop_xyz: M's cut loop (ordered, closed ring, planar at Z0), loop_col its colours.  Returns (V,C,T) where the first len(loop) vertices ARE the loop.
    Triangles are oriented outward (consistent with the loop's half-edges being the reverse of M's)."""
    p=dict(AX=(0.0,0.0),Rd=0.222,zd=0.138,zdr=0.124,Rpl=0.258,Rc=0.222,rc=0.0245,ncol=12,zcap=0.505,zcapt=0.605,zent=0.700,zcone=1.236,ztip=1.31,
           r0=0.195,r1=0.020,urn_xy=0.305)
    if params: p.update(params)
    rng=np.random.default_rng(seed)
    b=B(); AX=p['AX']
    STONE=np.array(col_stone,np.uint8); STONE_D=(STONE*0.82).astype(np.uint8); BRICK=np.array(col_brick,np.uint8)
    # ---- ids: loop first
    L=len(loop_xyz); b.add(loop_xyz,loop_col)
    # ---- drum footprint, urn footprints on the cap
    ND=192; drum0=b.add(ring(*AX,Z0,p['Rd'],ND),BRICK)
    NU=24; urn0=[]
    poly=Polygon(loop_xyz[:,:2]); poly=poly if poly.is_valid else poly.buffer(0)
    urn_pos=[]
    for sx in (1,-1):
        for sy in (1,-1):
            pos=None
            for t in np.arange(p['urn_xy']+0.02,0.22,-0.002):
                pt=Point(sx*t,sy*t)
                if poly.contains(pt) and poly.exterior.distance(pt)>=0.034: pos=(sx*t,sy*t); break
            urn_pos.append(pos)
    ts=[abs(q[0]) for q in urn_pos]; tm=min(ts); urn_pos=[(sx*tm,sy*tm) for sx in (1,-1) for sy in (1,-1)]   # symmetric
    print('  urn centres',[tuple(round(c,3) for c in q) for q in urn_pos],flush=True)
    for (ux,uy) in urn_pos: urn0.append(b.add(ring(ux,uy,Z0,0.020,NU),STONE))
    # ---- cap: CDT with Steiner points (coloured stone)
    P_all=np.concatenate(b.V)[:,:2]
    T,ex=cdt(P_all,list(range(L)),[list(drum0)]+[list(x) for x in urn0],area=0.00012)
    # drum footprint & urn footprints must be treated as holes -> their region is empty; orient later
    sid=b.add(np.c_[ex,np.full(len(ex),Z0)],STONE); assert sid[0]==len(P_all)
    b.fill(T)
    # ---- drum lateral: straight brick cylinder with a rounded shoulder, brick-course colour pattern, then a projecting stone cornice ring
    Rd=p['Rd']; zdr=p['zdr']
    zsh=0.072
    prof=[(Rd,0.0)]
    nrow=int(round(zsh/0.0085)); 
    for k in range(1,nrow+1): prof.append((Rd,zsh*k/nrow))
    for th in np.linspace(0,np.pi/2,9)[1:]:      # quarter-ellipse shoulder: radius Rd -> Rd-0.034, height zsh -> zdr
        prof.append((Rd-0.034*np.sin(th),zsh+(zdr-zsh)*(1-np.cos(th))))
    rings=[drum0]
    def brick_cols(row,r):
        nb=int(round(2*np.pi*r/0.025)); a=np.arange(ND)*2*np.pi/ND
        k=np.floor(a/(2*np.pi)*nb+0.5*(row%2)).astype(int)%nb
        rr=np.random.default_rng(row*977+nb)
        cell=rr.normal(0,1,nb); rowf=rr.normal(0,1)
        g=1+0.075*cell[k]+0.03*rowf
        mortar=((a/(2*np.pi)*nb+0.5*(row%2))%1.0<0.09)*0.07
        return np.clip(BRICK[None]*(g-mortar)[:,None],0,255)
    for i,(r,dz) in enumerate(prof[1:],1):
        ids=b.add(ring(*AX,Z0+dz,r,ND),brick_cols(i,r).astype(np.uint8)); rings.append(ids)
    for a_,c_ in zip(rings[:-1],rings[1:]): b.tri(strip(None,a_,c_))
    # stone cornice ring: soffit (flat, out to Rpl), vertical edge up to the drum top
    pl0=rings[-1]; zt=Z0+p['zd']
    pl1=b.add(ring(*AX,Z0+zdr,p['Rpl']-0.006,ND),STONE_D); pl1b=b.add(ring(*AX,Z0+zdr+0.004,p['Rpl'],ND),STONE_D)
    pl2=b.add(ring(*AX,zt,p['Rpl'],ND),STONE)
    b.tri(strip(None,pl0,pl1)); b.tri(strip(None,pl1,pl1b)); b.tri(strip(None,pl1b,pl2))
    # ---- column footprints on the drum top
    NC=p['ncol']; NR=20; cols=[]
    for k in range(NC):
        a=np.radians(15+360.0/NC*k); cx=AX[0]+p['Rc']*np.cos(a); cy=AX[1]+p['Rc']*np.sin(a)
        cols.append((cx,cy,a))
    colb=[b.add(ring(cx,cy,zt,p['rc']+0.0015,NR),STONE) for cx,cy,a in cols]
    # drum top: CDT (outer = pl2 ring, holes = column bases), Steiner stone
    P_all=np.concatenate(b.V)[:,:2]
    T,ex=cdt(P_all,list(pl2),[list(x) for x in colb],area=0.0004)
    sid=b.add(np.c_[ex,np.full(len(ex),zt)],STONE_D); b.fill(T)
    # ---- columns: shaft + capital
    Zcap=Z0+p['zcap']; Zcapt=Z0+p['zcapt']
    shaft_prof=[(p['rc']+0.0015,0.0),(p['rc']+0.003,0.012),(p['rc']+0.0005,0.03),(p['rc']+0.002,0.12),(p['rc'],(Zcap-zt)*0.55),(p['rc']-0.0015,Zcap-zt-0.012),(p['rc']-0.0015,Zcap-zt)]
    lobe=lambda a:0.0
    cap_tops=[]
    for ci,(cx,cy,a) in enumerate(cols):
        prev=colb[ci]
        for (r,dz) in shaft_prof[1:-1]:
            ids=b.add(ring(cx,cy,zt+dz,r,NR),STONE); b.tri(strip(None,prev,ids)); prev=ids
        # capital (bell with 8 leaf lobes), rings use 48 verts
        NCP=48; prev_s=prev
        # transition ring 20->48: build intermediate ring with 48 verts at same radius via fan-free stitching
        def stitch(ra,rb):
            na,nb=len(ra),len(rb); tris=[]; i=j=0
            while i<na or j<nb:
                ta=(i+1)/na; tb=(j+1)/nb
                if j>=nb or (i<na and ta<=tb): tris.append((ra[i%na],ra[(i+1)%na],rb[j%nb])); i+=1
                else: tris.append((ra[i%na],rb[(j+1)%nb],rb[j%nb])); j+=1
            return tris
        r0=b.add(ring(cx,cy,Zcap,p['rc']-0.0015,NCP),STONE); b.tri(stitch(prev_s,r0))   # prev_s is the 20-vertex ring 12 mm below
        capp=[(0.0265,0.010,0.0),(0.0285,0.016,0.0),(0.0250,0.022,0.0),(0.0280,0.036,0.10),(0.0330,0.056,0.16),(0.0365,0.078,0.16),(0.0390,0.088,0.0),(0.0400,0.098,0.0),(0.0400,0.1,0.0)]
        prev=r0
        for (r,dz,m) in capp:
            ids=b.add(ring(cx,cy,Zcap+dz*(Zcapt-Zcap)/0.1,r,NCP,mod=(lambda aa,m=m:m*np.cos(8*(aa-a)))),STONE*(0.97+0.06*rng.random()))
            b.tri(strip(None,prev,ids)); prev=ids
        cap_tops.append(prev)
    # ---- entablature underside: disc with column-top holes (Steiner coloured darker)
    Zeb=Z0+p['zcapt']; NE=96
    eb0=b.add(ring(*AX,Zeb,0.272,NE),STONE_D)
    P_all=np.concatenate(b.V)[:,:2]
    T,ex=cdt(P_all,list(eb0),[list(x) for x in cap_tops],area=0.0006)
    sid=b.add(np.c_[ex,np.full(len(ex),Zeb)],STONE_D); b.fill(T)
    ent_prof=[(0.274,0.005),(0.274,0.045),(0.283,0.047),(0.292,0.052),(0.292,0.066),(0.282,0.071),(0.268,0.080),(0.205,0.087)]
    prev=eb0
    for (r,dz) in ent_prof:
        ids=b.add(ring(*AX,Zeb+dz,r,NE),STONE if dz>0.03 else STONE_D); b.tri(strip(None,prev,ids)); prev=ids
    # ---- cone with slate pattern
    NK=384; Zcb=Z0+p['zent']; Zct=Z0+p['zcone']
    ncone=int((Zct-Zcb)/0.0030)+1
    zs=np.linspace(Zcb,Zct,ncone); tt_=(zs-Zcb)/(Zct-Zcb); rs=p['r1']+(p['r0']-p['r1'])*(1-tt_)**0.93   # very slightly convex profile
    palette=np.array([[122,124,130],[135,128,128],[170,138,128],[124,138,128],[104,110,120],[150,144,142],[182,146,136],[132,142,126],[160,120,112],[112,120,134]],np.float32)
    palette=(palette.mean(0)*0.5+palette*0.5)   # muted: the photo slate is pink-grey with only a hint of green
    wts=np.array([.16,.10,.10,.12,.14,.08,.08,.08,.06,.08]); wts/=wts.sum()
    ROWH=0.0125
    # shingle colours per (row,cell)
    def cone_colors(z,r):
        j=int((z-Zcb)/ROWH); nc=max(8,int(round(2*np.pi*r/0.0225)))
        cells=rng_cell(j,nc)
        a=np.arange(NK)*2*np.pi/NK+0.37
        k=np.floor((a/(2*np.pi))*nc+0.5*(j%2)).astype(int)%nc
        col=palette[cells[k]]
        f=((z-Zcb)/ROWH)%1.0; shade=0.86+0.14*np.clip(f*1.5,0,1)   # darker lower edge of each shingle
        return np.clip(col*shade*(0.95+0.1*np.random.default_rng(j*131+7).random(NK))[:,None],0,255)
    cellcache={}
    def rng_cell(j,nc):
        key=(j,nc)
        if key not in cellcache: cellcache[key]=np.random.default_rng(j*7919+nc).choice(len(palette),size=nc,p=wts)
        return cellcache[key]
    # copper-green foot band
    cone_rings=[prev]
    # first cone ring must match the 96-vertex entablature ring -> intermediate ring of NK verts at same radius
    r_first=b.add(ring(*AX,Zcb,p['r0'],NK,phase=0.37),(70,100,82));
    # stitch 96 -> 192 (both circles at nearly the same radius/height)
    # simple angular merge using precomputed angles
    allV=np.concatenate(b.V)
    def ang(ids): return np.mod(np.arctan2(allV[ids,1]-AX[1],allV[ids,0]-AX[0]),2*np.pi)
    def merge_rings(ra,rb):
        aa=ang(np.array(ra)); ab=ang(np.array(rb)); oa=np.argsort(aa); ob=np.argsort(ab); ra=np.array(ra)[oa]; rb=np.array(rb)[ob]; aa=aa[oa]; ab=ab[ob]
        na,nb=len(ra),len(rb); tris=[]; i=j=0
        while i<na or j<nb:
            tA=aa[i+1] if i+1<na else aa[0]+2*np.pi; tB=ab[j+1] if j+1<nb else ab[0]+2*np.pi
            if j>=nb or (i<na and tA<=tB): tris.append((ra[i%na],ra[(i+1)%na],rb[j%nb])); i+=1
            else: tris.append((ra[i%na],rb[(j+1)%nb],rb[j%nb])); j+=1
        return tris
    b.tri(merge_rings(prev,r_first))
    prev=r_first; allC=None
    for zi in range(1,ncone):
        z,r=zs[zi],rs[zi]
        c=cone_colors(z,r)
        if z-Zcb<0.012: c=np.array([70,100,82])+0*c; c=np.broadcast_to(c,(NK,3))
        ids=b.add(ring(*AX,z,r,NK,phase=0.37),c.astype(np.uint8)); b.tri(strip(None,prev,ids)); prev=ids
    # finial: collar, ball, spike
    VERD=np.array([108,128,114],np.uint8); fin=[(0.0215,0.0),(0.0215,0.018),(0.0165,0.020),(0.0145,0.026),(0.0185,0.034),(0.0200,0.040),(0.0185,0.046),(0.0125,0.052),(0.0060,0.060)]
    NF=24
    # reduce 192 -> 24 for the finial collar (ring 4 mm above the cone top, slightly wider)
    f0=b.add(ring(*AX,Zct+0.004,0.0215,NF),VERD); allV=np.concatenate(b.V); b.tri(merge_rings(prev,f0)); prev=f0
    for (r,dz) in fin[1:]:
        ids=b.add(ring(*AX,Zct+dz,r,NF),VERD); b.tri(strip(None,prev,ids)); prev=ids
    tip=b.add([AX[0],AX[1],Z0+p['ztip']],VERD)
    b.tri([(prev[i],prev[(i+1)%NF],tip[0]) for i in range(NF)])
    # ---- urns
    URN=[(0.020,0.0),(0.020,0.008),(0.014,0.010),(0.012,0.022),(0.019,0.035),(0.0255,0.055),(0.0255,0.075),(0.021,0.092),(0.012,0.104),(0.010,0.110),(0.0135,0.114),(0.0135,0.122),(0.006,0.128),(0.0075,0.134)]
    for k,(ux,uy) in enumerate(urn_pos):
        prev=urn0[k]
        for (r,dz) in URN[1:]:
            ids=b.add(ring(ux,uy,Z0+dz,r,NU),STONE*(0.95+0.07*rng.random())); b.tri(strip(None,prev,ids)); prev=ids
        tp=b.add([ux,uy,Z0+0.142],STONE); b.tri([(prev[i],prev[(i+1)%NU],tp[0]) for i in range(NU)])
    return b.out(L)
