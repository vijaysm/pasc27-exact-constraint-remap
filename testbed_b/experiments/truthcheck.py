import numpy as np, torch, torch_harmonics as th, ops, sys
sys.path.insert(0, ".")
D = np.load("data/test.npy")[:4]
sht = th.RealSHT(128, 256, lmax=86, mmax=86, grid="equiangular").double()
for lev in [0, 1]:
    ns_, nt_ = 32 * 2 ** lev, 72 * 2 ** lev
    src = ops.gauss_grid(ns_, 2 * ns_); tgt = ops.gauss_grid(nt_, 2 * nt_, (1 / 3) * ops.TWO_PI / (2 * nt_))
    fine = ops.equiangular_grid(128, 256); NL = 512 * 2 ** lev; big = ops.equiangular_grid(NL, 2 * NL)
    isht = th.InverseRealSHT(NL, 2 * NL, lmax=86, mmax=86, grid="equiangular").double()
    F2T, B2T, B2S, F2S, T = ops.Transfer(fine, tgt), ops.Transfer(big, tgt), ops.Transfer(big, src), ops.Transfer(fine, src), ops.Transfer(src, tgt)
    w = tgt.area / tgt.area.sum()
    for d in D[:2]:
        up = isht(sht(torch.tensor(d))).numpy()
        for c in range(3):
            old, new = F2T.W(d[c]), B2T.W(up[c]); xo, xn = F2S.W(d[c]), B2S.W(up[c])
            sc = np.sqrt(np.sum(w * (new - np.sum(w * new)) ** 2))
            e_truth = np.sqrt(np.sum(w * (old - new) ** 2)) / sc
            e_fv2 = np.sqrt(np.sum(w * (T.fv2(xn) - new) ** 2)) / sc
            print(lev, c, f"truth diff {e_truth:.2e}  FV2 err {e_fv2:.2e}  src diff {np.abs(xo-xn).max()/np.abs(xn).max():.1e}")
