"""comb.py base.npz soup.npz [soup2.npz...] out.npz : concatenate colour-split base mesh and corner-soup parts (no welding)."""
import sys, numpy as np
def soup_to_mesh(P, C):
    n = len(P); return P.reshape(-1, 3), np.clip(np.rint(C.reshape(-1, 3)), 0, 255).astype(np.uint8), np.arange(n * 3).reshape(-1, 3)
def combine(base, soups):
    V = [base['V']]; C = [base['C']]; F = [base['F']]; off = len(base['V'])
    for s in soups:
        v, c, f = soup_to_mesh(s['P'], s['C']); V.append(v); C.append(c); F.append(f + off); off += len(v)
    return np.concatenate(V), np.concatenate(C), np.concatenate(F)
if __name__ == '__main__':
    b = np.load(sys.argv[1]); ss = [np.load(a) for a in sys.argv[2:-1]]
    V, C, F = combine(b, ss); np.savez(sys.argv[-1], V=V, C=C, F=F); print(len(V), len(F))
