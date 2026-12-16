import sys; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/s3')
import numpy as np, manifold3d as M
from manifold3d import Manifold
def build():
    def box(h,z0,z1): return Manifold.cube([2*h,2*h,z1-z0]).translate([-h,-h,z0])
    lo=box(0.364,0.9300,0.9485)-box(0.338,0.92,0.96); up=box(0.356,0.9485,0.9630)-box(0.338,0.94,0.97)
    lo2=box(0.362,0.9300,0.9440)-box(0.338,0.92,0.96)
    U=Manifold.batch_boolean([lo,up],M.OpType.Add); ms=U.to_mesh()
    V=np.array(ms.vert_properties[:,:3],float); F=np.array(ms.tri_verts,np.int64); return V,F
if __name__=='__main__':
    V,F=build(); print(len(V),len(F))
