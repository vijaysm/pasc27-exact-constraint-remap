import sys, os, pickle, numpy as np
ZS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'zeroshot'); sys.path.insert(0, ZS)
os.chdir(ZS)
from evalcore import *
for tag in sys.argv[1:]:
    S, T = pickle.load(open(os.path.join(CACHE, f"meshes_{tag}.pkl"), "rb"))
    O, moms = cached_overlaps(tag, S, T)
    O = O.tocsr()
    # orientation: want target x source
    A = O.T.tocsr() if O.shape == (S.n, T.n) else O
    P = MeshPair(S, T, O, moms); c = CandV3(P.src, P.tgt)
    key = set((c.r.astype(np.int64) * S.n + c.s).tolist())
    Ac = A.tocoo()
    inpat = np.array([ (int(i)*S.n+int(j)) in key for i, j in zip(Ac.row, Ac.col)])
    area = Ac.data
    print(tag, "nnz(A)", Ac.nnz, "edges", len(c.r), "frac nnz covered %.4f" % inpat.mean(),
          "frac overlap area covered %.6f" % (area[inpat].sum()/area.sum()),
          "rows fully covered %.4f" % np.mean(np.bincount(Ac.row[~inpat], minlength=T.n)==0), flush=True)
