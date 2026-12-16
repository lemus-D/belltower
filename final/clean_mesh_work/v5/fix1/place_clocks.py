"""fix1/place_clocks.py : build the 4 clock solids in the tower-local frame -> clocks_soup.npz (P (n,3,3), C (n,3,3) colours). Closed manifold per clock."""
import sys, json; sys.path.insert(0, 'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix1')
import numpy as np, clock
reg = json.load(open('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/regions.json'))['clocks']
NV = [(0, 1, 0), (-1, 0, 0), (0, -1, 0), (1, 0, 0)]
V, F, fid, U = clock.build(10, 10)
Cf = clock.colour_of(fid)
PP = []; CC = []
for k in range(4):
    c = np.array(reg[k]['centre_local'], float); n = np.array(reg[k]['normal_local'], float); n /= np.linalg.norm(n)
    r = np.cross([0, 0, 1.0], np.array(NV[k], float)); r -= n * (r @ n); r /= np.linalg.norm(r)
    u = np.cross(n, r)                                # up
    assert u[2] > 0.99 and abs(np.linalg.det(np.c_[r, -n, u]) - 1) < 1e-9
    M3 = np.c_[r, -n, u]
    W = V @ M3.T + c
    tri = W[F]
    PP.append(tri); CC.append(np.repeat(Cf[:, None, :], 3, 1))
    print(k, c, n.round(4))
np.savez('clocks_soup.npz', P=np.concatenate(PP), C=np.concatenate(CC))
print('clock tris', sum(len(p) for p in PP))
