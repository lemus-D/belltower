import sys, json; sys.path.insert(0,'C:/Colmap/belltower_proj/final/clean_mesh_work/v5/fix2')
import numpy as np, clock2 as clock
reg = json.load(open('C:/Colmap/belltower_proj/final/clean_mesh_work/v5/regions.json'))['clocks']
NV = [(0, 1, 0), (-1, 0, 0), (0, -1, 0), (1, 0, 0)]
V, F, fid, U = clock.build(10, 10)
print('components', len(U.decompose()), 'genus', U.genus(), 'status', U.status())
Cf = clock.colour_of(fid)
PP = []; CC = []
for k in range(4):
    c = np.array(reg[k]['centre_local'], float); n = np.array(reg[k]['normal_local'], float); n /= np.linalg.norm(n)
    r = np.cross([0, 0, 1.0], np.array(NV[k], float)); r -= n * (r @ n); r /= np.linalg.norm(r)
    u = np.cross(n, r)
    M3 = np.c_[r, -n, u]; assert abs(np.linalg.det(M3) - 1) < 1e-9
    W = V @ M3.T + c
    PP.append(W[F]); CC.append(np.repeat(Cf[:, None, :], 3, 1))
np.savez('clocks_soup2.npz', P=np.concatenate(PP), C=np.concatenate(CC)); print('tris', sum(len(p) for p in PP))
