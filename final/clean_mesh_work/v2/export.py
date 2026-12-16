import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common2 import *
def export(npz,out):
    R,ce2=frame(); d=np.load(npz); Y,C,F=d['Y'],d['C'],d['F']
    X=(Y.astype(np.float64)@R+ce2).astype(np.float32)
    write_ply(out,X,C,F); print('wrote',out,len(X),len(F))
if __name__=='__main__': export(sys.argv[1],sys.argv[2])
