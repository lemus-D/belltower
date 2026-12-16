import sys
from PIL import Image, ImageDraw
OUT='C:/Colmap/belltower_proj/final/clean_mesh_work/cmp_out/'
regs=['1_plaza','2_arcade','3_shaft','4_clocks','5_belfry','6_cupola','7_spire']
for rn in regs:
    for vn in ('face','corner'):
        ims=[Image.open(f'{OUT}{l}_{rn}_{vn}.png') for l in 'MAB']
        w,h=ims[0].size; pad=6
        can=Image.new('RGB',(3*w+4*pad,h+28),(255,255,255)); d=ImageDraw.Draw(can)
        for i,(im,l) in enumerate(zip(ims,['M (MVS Poisson)','A (splat TSDF)','B (splat+MVS Poisson)'])):
            can.paste(im,(pad+i*(w+pad),28)); d.text((pad+i*(w+pad)+4,8),l,fill=(200,0,0))
            d.line([(pad+i*(w+pad),28+h//2),(pad+i*(w+pad)+w,28+h//2)],fill=(0,120,255))
        can.save(f'{OUT}cmp_{rn}_{vn}.png')
