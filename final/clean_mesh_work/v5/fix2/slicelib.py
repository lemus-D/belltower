import numpy as np
def slice_plane(V, F, nvec, dd, eps=1e-7):
    """split triangles crossed by plane n.x=dd. returns V (extended), F"""
    s = V @ nvec - dd
    sg = np.where(np.abs(s) < eps, 0, np.sign(s)).astype(np.int8)
    a, b, cc = F[:, 0], F[:, 1], F[:, 2]
    sa, sb, sc = sg[a], sg[b], sg[cc]
    cross = np.stack([sa * sb == -1, sb * sc == -1, sc * sa == -1], 1); ncr = cross.sum(1)
    if ncr.sum() == 0: return V, F
    e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    ce = e[cross]; ces = np.sort(ce, 1)
    key = ces[:, 0] * len(V) + ces[:, 1]; uk, ui, inv = np.unique(key, return_index=True, return_inverse=True)
    A = ces[ui, 0]; B = ces[ui, 1]; t = s[A] / (s[A] - s[B])
    newP = V[A] + t[:, None] * (V[B] - V[A]); newid = len(V) + np.arange(len(uk))
    emid = np.full((len(F), 3), -1, np.int64); emid[cross] = newid[inv.ravel()]
    V = np.vstack([V, newP]); keep = ncr == 0; out = [F[keep]]
    t2 = np.nonzero(ncr == 2)[0]
    if len(t2):
        Ft = F[t2]; Et = emid[t2]; cr = cross[t2]
        vi = np.where(cr[:, 0] & cr[:, 2], 0, np.where(cr[:, 0] & cr[:, 1], 1, 2)); ar_ = np.arange(len(t2))
        v = Ft[ar_, vi]; aa = Ft[ar_, (vi + 1) % 3]; bb = Ft[ar_, (vi + 2) % 3]; p = Et[ar_, vi]; q = Et[ar_, (vi + 2) % 3]
        out += [np.stack([v, p, q], 1), np.stack([p, aa, bb], 1), np.stack([p, bb, q], 1)]
    t1 = np.nonzero(ncr == 1)[0]
    if len(t1):
        Ft = F[t1]; Et = emid[t1]; cr = cross[t1]; ei = np.argmax(cr, 1); ar_ = np.arange(len(t1))
        aa = Ft[ar_, ei]; bb = Ft[ar_, (ei + 1) % 3]; c_ = Ft[ar_, (ei + 2) % 3]; m = Et[ar_, ei]
        out += [np.stack([aa, m, c_], 1), np.stack([m, bb, c_], 1)]
    return V, np.concatenate(out)
def hash01(*a):
    h = np.uint64(1469598103934665603)
    with np.errstate(over='ignore'):
        for x in a:
            x = np.asarray(x).astype(np.int64).astype(np.uint64)
            h = (h ^ x) * np.uint64(1099511628211); h ^= h >> np.uint64(29)
    return (h % np.uint64(1000003)).astype(np.float64) / 1000003.0
