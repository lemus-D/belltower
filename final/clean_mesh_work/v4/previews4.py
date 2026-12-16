import sys; sys.path.insert(0,'.')
import numpy as np
from PIL import Image
from common2 import *
from rend import *
W_='C:/Colmap/belltower_proj/final/clean_mesh_work/'
d=np.load('cache/s6e.npz'); Y,C,F=d['Y'],d['C'],d['F']
which=sys.argv[1:] or ['full','corner','spire','belfry','arcade','clock','deck','cup']
def Z(lo,hi):
    q=Y[F][:,:,2]; return F[(q.min(1)>lo)&(q.max(1)<hi)]
if 'full' in which: sheet(Y,C,F,[0,90,180,270],-0.2,6.1,0.8,420,W_+'preview_v4_full.png')
if 'corner' in which: sheet(Y,C,F,[45,135,225,315],-0.2,6.1,0.8,420,W_+'preview_v4_full_corner.png')
if 'spire' in which: sheet(Y,C,F,[0,45],4.3,6.0,0.42,640,W_+'preview_v4_closeup_spire_cupola.png')
if 'belfry' in which: sheet(Y,C,F,[0,45],2.6,4.7,0.45,560,W_+'preview_v4_closeup_belfry_clocks.png')
if 'arcade' in which: sheet(Y,C,F,[0,45],-0.15,1.5,0.9,640,W_+'preview_v4_closeup_arcade.png')
if 'clock' in which: sheet(Y,C,F,[0,45],2.9,3.8,0.40,700,W_+'preview_v4_closeup_clock.png')
if 'deck' in which: sheet(Y,C,Z(0.8,1.3),[90],-1.0,1.0,0.85,800,W_+'preview_v4_deck_top.png',elev=89)
if 'cup' in which:  sheet(Y,C,Z(4.4,9),[90],-1.0,1.0,0.5,800,W_+'preview_v4_cupola_top.png',elev=89)
if 'low' in which:
    sheet(Y,C,Z(-9,1.5),[30,120],-0.5,1.3,1.1,640,W_+'preview_v4_arcade_above.png',elev=-18)
print('done')
