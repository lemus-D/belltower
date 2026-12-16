import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import *
Y,C,F=load_v4(); print(len(Y),len(F)); print(Y.min(0),Y.max(0))
d=np.load(W+'v4/cache/s6f.npz'); print(d['Y'].shape, d['Y'].min(0), d['Y'].max(0))
R,ce2=frame(); print(R,ce2)
