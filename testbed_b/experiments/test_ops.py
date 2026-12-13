import numpy as np, torch, torch_harmonics as th
from ops import *
rng = np.random.default_rng(0)
fine = equiangular_grid(128, 256, "fine")
src = gauss_grid(32, 64, 0.0, "src")
tgt = gauss_grid(72, 144, (1/3) * TWO_PI / 144, "tgt")
T = Transfer(src, tgt); F2S = Transfer(fine, src); F2T = Transfer(fine, tgt)
print("full row rank (Lemma):", T.rank_ok)
X = rng.normal(size=src.shape)
tot = lambda g, Y: float(np.sum(g.area * Y))
print("FV1 global cons err:", abs(tot(tgt, T.W(X)) - tot(src, X)))
print("A W x - x max:", np.abs(T.A(T.W(X)) - X).max())
Y = T.project(T.W(X) + rng.normal(size=tgt.shape), X)
print("projected: A y - x max:", np.abs(T.A(Y) - X).max(), " global:", abs(tot(tgt, Y) - tot(src, X)))
Y2 = T.fv2(X)
print("FV2 global cons err:", abs(tot(tgt, Y2) - tot(src, X)), " bounds ok:", Y2.min() >= X.min() - 1e-12 and Y2.max() <= X.max() + 1e-12)
# FV2 unlimited exactness for a field linear in (lam, mu) away from the seam: f = mu
Xmu = F2S.W(np.repeat(fine.mu_c[:, None], 256, 1)) * 0 + np.repeat(src.mu_mid[:, None], 64, 1)
exact = np.repeat(tgt.mu_mid[:, None], 144, 1)
print("FV2 (unlimited) error on f=mu:", np.abs(T.fv2(Xmu, limit=False) - exact).max(), " FV1:", np.abs(T.W(Xmu) - exact).max())
# fine -> coarse aggregation is exact averaging of piecewise constant
Ff = rng.normal(size=fine.shape)
print("fine->src mean preserved:", abs(tot(src, F2S.W(Ff)) - tot(fine, Ff)))
# spectral transfer with longitude phase shift: test with a smooth field
sht = th.RealSHT(32, 64, lmax=32, mmax=32, grid="legendre-gauss").double()
isht = th.InverseRealSHT(72, 144, lmax=32, mmax=32, grid="legendre-gauss").double()
lam_s = src.lam_c; mu_s = src.mu_c
f = lambda mu, lam: (1 - mu**2)**1.5 * np.cos(3 * lam) + np.sqrt(1 - mu**2) * np.sin(lam) + mu
Xs = f(mu_s[:, None], lam_s[None, :])
c = sht(torch.tensor(Xs))
m = torch.arange(c.shape[-1], dtype=torch.float64)
c = c * torch.exp(1j * m * (tgt.lam_c[0]))
Yt = isht(c).numpy()
print("spectral pointwise err (smooth, bandlimited):", np.abs(Yt - f(tgt.mu_c[:, None], tgt.lam_c[None, :])).max())
Lphi, Llam = bilinear_matrices(src, tgt)
print("bilinear reproduces constants:", np.abs(Lphi @ np.ones(src.shape) @ Llam.T - 1).max())
