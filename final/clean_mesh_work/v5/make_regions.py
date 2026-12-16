import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import *
R, ce2 = frame()
P = json.load(open('t9_planes.json')); CK = json.load(open('t7_clocks.json'))
TV = {(1, 1): np.array([1, 0, 0]), (0, -1): np.array([0, 1, 0]), (1, -1): np.array([-1, 0, 0]), (0, 1): np.array([0, -1, 0])}

def planes():
    out = {}
    for k, v in P.items():
        out[k] = dict(axis=v['axis'], sign=v['sign'], s0=v['s0'], slope=v['slope'],
                      formula='s(z)=%.4f%+.5f*z where s=sign*coord_axis (fit z 1.1-3.7, resid 0.0003)' % (v['s0'], v['slope']),
                      s_at_z1=v['s0'] + v['slope'], s_at_z3p8=v['s0'] + v['slope'] * 3.8)
    return out

def face3d(key, t, zc):
    ax, sg = key; k = '%d_%d' % (ax, sg); b = P[k]['slope']; s = P[k]['s0'] + b * zc
    p = np.zeros(3); p[ax] = sg * s
    tv = TV[(ax, sg)]; p = p + tv * t; p[2] = zc
    n = np.zeros(3); n[ax] = sg; n[2] = -b; n /= np.linalg.norm(n)
    return p, n, tv

clocks = []
for ks, v in CK.items():
    key = eval(ks); p, n, tv = face3d(key, v['t'], v['z'])
    clocks.append(dict(face=dict(axis='xy'[key[0]], sign=key[1]), centre_local=p.round(4).tolist(), normal_local=n.round(4).tolist(),
                       dial_radius=0.184, screen_right_dir_local=tv.tolist(), measured_t=round(v['t'], 4), measured_z=round(v['z'], 4),
                       note='radius = bezel groove edge fitted to depth map (robust across 4 faces); centres scatter +-0.01, use common z=3.36'))
openings = []
for key in [(1, 1), (0, -1), (1, -1), (0, 1)]:
    for row, zc in enumerate((1.542, 2.168, 2.798)):
        for t in (-0.111, 0.111):
            p, n, tv = face3d(key, t, zc)
            openings.append(dict(face=dict(axis='xy'[key[0]], sign=key[1]), row=row, centre_local=p.round(4).tolist(), face_t=t,
                                 width=0.060, height=0.128, current_recess_depth=0.025, suggested_depth=0.030))

J = dict(
    note='ALL coordinates TOWER-LOCAL (z up; x,y parallel to shaft faces; axis ~ (0,0)). world(COLMAP)=local@R+ce2 ; local=(world-ce2)@R.T. Units = tower units (belfry width 0.69). cheb = max(|x|,|y|). Source mesh: v4 ply.',
    frame=dict(R_rows_ex_ey_up=R.tolist(), ce2=ce2.tolist(), helpers='v5/load.py load_v4()/to_local(); v5/render_close.py render()'),
    axis=dict(centre_xy=[0.0, 0.0], up=[0, 0, 1], note='shaft centre drifts <0.004 from (0,0); shaft tapers/leans slightly (shaft_face_planes)'),
    heights=dict(
        ground_plaza=-0.145,
        step_tread_z=[-0.075, -0.092, -0.110, -0.127, -0.145],
        step_riser_cheb=[0.875, 0.922, 0.972, 1.022],
        step_note='concentric square steps, same on all 4 sides: landing z=-0.075 from arcade wall (cheb 0.735) to 0.875; treads -0.092 [0.875,0.922], -0.110 [0.922,0.972], -0.127 [0.972,1.022]; plaza -0.145 beyond. 4 risers of 0.0175, treads ~0.05 deep. Captured ground ends ~1.07 and is ragged beyond.',
        arcade_floor=-0.060,
        arcade_floor_note='loggia floor median -0.060 but lumpy (-0.075..-0.01); opening sills -0.047; door panel base -0.052',
        under_tower_plate=-0.149,
        under_tower_plate_note='bottom closure of the shaft: fan-triangulated flat square cheb<0.35 at z=-0.149, visible through floor gaps',
        arch_springing_side_bays=0.367, arch_crown_side_bays=0.480, side_arch_radius=0.113,
        arch_springing_centre_bay=0.37, arch_crown_centre_bay=0.50, centre_arch_radius=0.13,
        centre_arch_note='centre (door) bay values INFERRED from front render (opening occluded by door), +-0.01',
        loggia_vault_soffit=0.515,
        vault_cut_seam=0.44,
        vault_cut_note='v4 deleted everything z<0.445 inside the loggia (cheb 0.375-0.62); leaves ragged lip of vault/jamb sheets at z 0.42-0.44',
        entablature_z=[0.52, 0.69], cornice_z=[0.69, 0.78], cornice_max_cheb=0.789, cornice_peak_z=0.745,
        balustrade_z=[0.78, 0.925], balustrade_parts=dict(balusters=[0.78, 0.85], top_rail=[0.85, 0.925], rail_cheb=[0.714, 0.733]),
        arcade_roof_deck=0.930, deck_note='flat slab z 0.925-0.930 with square opening cheb<0.35 where the shaft rises',
        shaft_base=0.93, shaft_plain_wall=[1.0, 3.72], shaft_top_balustrade=[3.72, 3.90],
        belfry_stage=[3.90, 4.545], belfry_cornice_z=[4.35, 4.46], belfry_rail_z=[4.46, 4.545],
        weld_height_modelled_top=4.545,
        weld_note='cut loop planar at z=4.545 (ZB in v4/s6_fix.py); vertices z>=4.545 (84k) are the parametric top from v4/top.py',
        clock_centre_z=3.36, mesh_zmin=-0.158, mesh_zmax=5.855),
    shaft_face_planes=planes(),
    shaft_half_width=dict(z1=0.348, z3p8=0.334),
    belfry=dict(wall_plane_cheb={'+x': 0.331, '-x': 0.321, '+y': 0.318, '-y': 0.331}, recess_plane=0.281, recess_depth=0.05,
                zb=3.905, arch_top=4.285, side_top=4.195, arch_hw=0.088, side_hw=0.040, side_off=0.217,
                tc={'+x': -0.009, '-x': -0.009, '+y': 0.0075, '-y': 0.0035}, source='v4/s6_fix.py BF dict, checked against close-up render'),
    clocks=clocks,
    shaft_openings=dict(count=24, per_face=6, rows_z=[1.542, 2.168, 2.798], t_offsets=[-0.111, 0.111], width=0.060, height=0.128,
                        current_recess='~0.025 deep, lumpy', items=openings,
                        extra='+y face: a pale small sunken blotch at t=-0.034, z=1.057 (and a pale rectangle near z~1.04 in the colour render): probably a real small vent; geometry is just a dent'),
    arcade_footprint=dict(
        outer_half_width=0.735,
        outer_note='pier/pilaster faces cheb 0.737-0.739; spandrel panels 0.728; entablature 0.740-0.744; cornice to 0.789',
        inner_wall_half_width=0.345, loggia_depth=0.39, bays_per_face=3,
        side_bay_opening_t=[[-0.596, -0.372], [0.372, 0.596]], side_bay_width=0.224, centre_bay_opening_t=[-0.13, 0.13],
        pier_t_ranges_mirrored=[[0.13, 0.37], [0.596, 0.74]], pier_depth_from_outer_face=0.16,
        pilasters=dict(t_centres=[-0.71, -0.27, 0.27, 0.71], width=0.06, proud_by=0.009),
        arch_surround_width=0.03, roundels_z=0.54, keystone_z=[0.50, 0.56],
        door=dict(hw=0.064, zb=-0.052, zt=0.262, recess=0.012, back_wall_plane=0.344),
        inferred='roundel/keystone positions and the dark ovals beside the door (z~0.2) are read off renders, not fitted'),
    problem_areas=dict(
        summary='1 component, 1.77M tris, 0 non-manifold edges, 1572 boundary edges in 141 loops',
        open_holes_big=[
            dict(id='H1', perimeter=4.02, verts=629, centre=[-0.285, 0.559, 0.192], bbox_min=[-0.580, 0.382, -0.061], bbox_max=[-0.094, 0.662, 0.506], where='+y loggia, x<0 half: floor to vault (white blob in underside view)'),
            dict(id='H2', perimeter=1.33, verts=207, centre=[0.583, 0.267, 0.023], bbox_min=[0.431, 0.183, -0.060], bbox_max=[0.652, 0.382, 0.197], where='+x loggia near pier base / floor'),
            dict(id='H3', perimeter=1.11, verts=173, centre=[-0.626, -0.242, 0.107], bbox_min=[-0.648, -0.305, -0.049], bbox_max=[-0.549, -0.153, 0.332], where='-x loggia, side-bay jamb')],
        pinholes=dict(total=138, by_region={'loggia z -0.06..0.52': 65, 'belfry z>3.8': 38, 'plaza plate y~-1.03 z<-0.1': 15, 'deck z=0.93 near (-0.4,-0.35)': 12, 'balustrade corners (+-0.72,+-0.72,0.85)': 4, 'shaft base z 0.95-0.98': 4}, file='v5/t18_loops.json'),
        junk_in_arcade=[
            'ragged lip of vault and jamb sheets at z 0.42-0.44 around all 12 bays; 25 clusters in v5/t23_junk.json e.g. (0.665,-0.114,0.425), (-0.115,-0.663,0.43), (-0.581,0.658,0.432), (0.662,0.389,0.428)',
            'teal vault soffit sheets (39.8k verts, z 0.38-0.52) with ragged lower edges; colour is not Guastavino tile/stone',
            'lantern/star-shaped medallion blob and shards hanging from the vault over the +y door bay (~(0,0.55,0.45))',
            'blotchy lumpy floor (-0.075..-0.01) in grey/teal/brown patches; small stub at (0.655,-0.583,0.26)',
            'fan-triangulated pier-stub tops (hatching) at the corner piers; tiny dark ovals on the inner wall beside the door (z~0.2)',
            'bumps on outer jambs of side bays e.g. (-0.375,0.288,0.03), (0.375,0.34,0.38)'],
        under_tower=[
            'fan-triangulated plate under the shaft (cheb<0.35, z=-0.149): radial sliver triangles, smeared colour',
            'loggia floor z=-0.06 vs plate z=-0.149: 0.09 gap leaves a dark open lip at cheb 0.36-0.38',
            'vault underside lumpy (Laplacian roughness p90 0.42 edge-lengths) and uniformly teal'],
        lumpy_ragged=[
            dict(region='plaza and steps z<-0.07 cheb>0.72', rough_p90=0.60, issue='right heights, ragged edges, blotchy colour; lump at NW corner (x<-1.07,y>0.3), spikes to cheb 1.12'),
            dict(region='loggia floor/vault cheb 0.36-0.73 z<0.55', rough_p90=0.42, issue='see junk list'),
            dict(region='belfry z 3.90-4.45', rough_p90=0.61, issue='bumpy pilasters, cornice and balustrade bands, corner bulges at z 4.42-4.46 (cheb 0.35); recess panels already clean'),
            dict(region='shaft-top balustrade z 3.72-3.90', rough_p90=0.22, issue='soft blobby balusters'),
            dict(region='arcade balustrade z 0.78-0.93', rough_p90=0.41, issue='saw-tooth baluster band and rail edge; corner post stumps'),
            dict(region='roof deck rim z 0.93 cheb 0.70-0.735', rough_p90=0.43, issue='dark ragged rim, craters near (-0.4,-0.35,0.93); interior flat and clean'),
            dict(region='arch surrounds, pilasters, entablature', rough_p90=0.22, issue='soft relief, recognisable; replace with crisp profiles'),
            dict(region='clock faces z 3.36', rough_p90=0.30, issue='flat disc, 2 mm groove, colour decal only'),
            dict(region='24 shaft openings', rough_p90=0.30, issue='soft rounded recesses with debris')]),
    files=dict(renderer='C:/Colmap/belltower_proj/final/clean_mesh_work/v5/render_close.py', loader='C:/Colmap/belltower_proj/final/clean_mesh_work/v5/load.py',
               images='v5/t4_face_*.png t6_clocks.png t10_arc_front*.png t13_top.png t19_plan_low.png t19_underside.png t21_*.png t16_deck.png',
               loops='v5/t18_loops.json', junk='v5/t23_junk.json'))
json.dump(J, open('regions.json', 'w'), indent=1)
print('ok')
