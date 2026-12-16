import sys
sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5'); sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/clk')
import numpy as np
from load import load_v4
from build_clock import face_frames
Y,C,F=load_v4()
for c,r,u,n,face in face_frames():
    P=Y-c; h=P@n; x=P@r; y=P@u; rad=np.hypot(x,y)
    m=(np.abs(h)<0.05)&(rad<0.30)
    for lo,hi in ((0,0.9),(0.9,1.1),(1.1,1.35),(1.35,1.8)):
        s=m&(rad>=lo*0.184)&(rad<hi*0.184)
        print(face, lo,hi, s.sum(), np.percentile(h[s],[2,25,50,75,98]).round(4))
