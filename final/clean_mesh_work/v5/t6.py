import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *; from render_close import *
Y,C,F=load_v4()
rows=[]
for key,az in FACE_AZ.items():
    c,g,d=render(Y,C,F,az,0,(0,0,3.45),0.40,0.45,400,dens=14)
    rows.append(np.concatenate([c,g],1))
Image.fromarray(np.concatenate([np.concatenate(rows[:2],1),np.concatenate(rows[2:],1)],0)).save('t6_clocks.png')
