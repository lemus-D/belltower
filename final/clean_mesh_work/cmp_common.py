import sys, numpy as np
sys.path.insert(0,'C:/Colmap/belltower_proj/recon')
from tower_frame import tower_frame
VT=np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),("r","u1"),("g","u1"),("b","u1")])
def read_mesh(p):
    data=open(p,'rb').read()
    end=data.index(b"end_header")+len(b"end_header"); end+=2 if data[end:end+2]==b"\r\n" else 1
    hdr=data[:end].decode().splitlines()
    nv=int(next(l for l in hdr if l.startswith("element vertex")).split()[2])
    nf=int(next(l for l in hdr if l.startswith("element face")).split()[2])
    V=np.frombuffer(data,VT,count=nv,offset=end)
    X=np.stack([V["x"],V["y"],V["z"]],1).astype(np.float32)
    C=np.stack([V["r"],V["g"],V["b"]],1)
    F=np.frombuffer(data,np.dtype([("n","u1"),("i","<i4",3)]),count=nf,offset=end+nv*VT.itemsize)["i"].copy()
    return X,C,F
