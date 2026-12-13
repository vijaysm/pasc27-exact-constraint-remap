"""Write the level 0 structured caches data/s_{train,test,ood}.npz exactly as cross_arch.py does (needed by
refine_study.train_stats and learned_eval.py) without training a model.
Usage: python prep_cache.py
"""
import os, numpy as np, ops

fine = ops.equiangular_grid(128, 256); src = ops.gauss_grid(32, 64); tgt = ops.gauss_grid(72, 144, (1 / 3) * ops.TWO_PI / 144)
F2S, F2T = ops.Transfer(fine, src), ops.Transfer(fine, tgt)
for s in ["train", "test", "ood"]:
    cache = f"data/s_{s}.npz"
    if os.path.exists(cache):
        continue
    D = np.load(f"data/{s}.npy")
    X = np.stack([[F2S.W(f) for f in d] for d in D]); U = np.stack([[F2T.W(f) for f in d] for d in D])
    Ft = np.stack([[F2T.W(q) for q in ops.fluxes(d[0], d[1], d[2], fine.mu_c)] for d in D])
    np.savez(cache, X=X, U=U, Ft=Ft)
    print("wrote", cache, X.shape)
