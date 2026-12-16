import sys,os
from PIL import Image, ImageDraw
OUT='C:/Colmap/belltower_proj/final/clean_mesh_work/cmp_out/'
lab=sys.argv[1]; regs=sys.argv[2:]
for rn in regs:
    for vn in ('face','corner'):
        ims=[Image.open(f'{OUT}{l}_{rn}_{vn}.png') for l in ('M',lab)]
        w,h=ims[0].size; pad=6
        can=Image.new('RGB',(2*w+3*pad,h+4),(255,255,255))
        for i,im in enumerate(ims): can.paste(im,(pad+i*(w+pad),2))
        can.save(f'{OUT}ms_{lab}_{rn}_{vn}.png')
