import sys, os, pickle, numpy as np
ZS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'zeroshot'); sys.path.insert(0, ZS)
os.chdir(ZS)
from evalcore import *
from common_v3 import build_pair
for k in map(int, sys.argv[1:]):
    S, T, O, moms = build_pair(k)
    P = MeshPair(S, T, O, moms); c = CandV3(P.src, P.tgt)
    A = (O.T if O.shape == (S.n, T.n) else O).tocoo()
    key = set((c.r.astype(np.int64) * S.n + c.s).tolist())
    inpat = np.array([(int(i)*S.n+int(j)) in key for i, j in zip(A.row, A.col)])
    print(f"his L{k}", "frac nnz %.4f" % inpat.mean(), "frac area %.6f" % (A.data[inpat].sum()/A.data.sum()),
          "rows full %.4f" % np.mean(np.bincount(A.row[~inpat], minlength=T.n)==0), flush=True)
