import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5')
import numpy as np, json
from load import load_v4
from render_close import render, FACE_AZ
from PIL import Image
Y,C,F=load_v4()
d=json.load(open('regions.json'))['clocks']
for k,c in enumerate(d):
    f=(0 if c['face']['axis']=='x' else 1, c['face']['sign'])
    az=FACE_AZ[f]
    col,gry,dep=render(Y,C,F,az,0,c['centre_local'],0.26,0.26,900)
    Image.fromarray(col).save(f'clk/orient_{k}.png')
    Image.fromarray(col[:,::-1]).save(f'clk/orient_{k}_flip.png')
    print(k,f,az)
