"""Shared setup for learned transfer operators: kind in {structured, unstructured}, arch in {sfno, gnn}, level k.

Structured level k: Gauss cells (32 2^k)x(64 2^k) -> (72 2^k)x(144 2^k). Unstructured level k: cubed sphere
ne 16 2^k -> Voronoi level 5+k. SFNO acts on a 72 2^k x 144 2^k Gauss grid (on the unstructured pair through
barycentric and bilinear interpolation); the GNN acts on the target mesh graph. Every model is a residual on
FV2 and is wrapped by the projection of Proposition 3.4. Truth: torch-harmonics shallow water snapshots (T85).

Device support (GPU round): Setup(..., device="cuda", solver="auto", proj="P"|"P2", width, layers). With the defaults
(device="cpu", proj="P", width/layers None) the code path and the results are those of round 4. The projection inside
the forward pass then uses tproj.SparseProjector (unstructured, or P2 on either pair) or the separable form
(structured P). See tproj.py for the solver choice.
"""
import os, pickle, numpy as np, torch, torch.nn as nn, scipy.sparse as sp, torch_harmonics as th
from torch_geometric.nn import GINEConv
from torch_harmonics.examples.models import SphericalFourierNeuralOperator as SFNO
import ops, analytic as an
from umesh import UTransfer, build_fv2_fast, fv2_fast, _gnomonic_basis, averaging_matrix
from hoproj import HOStructured, HOStructuredLU, HOUnstructured
from tproj import SparseProjector
from xa_helpers import barycentric_matrix, grid_bilinear_matrix, edge_features, to_torch, sph


class GNN(nn.Module):
    def __init__(self, nin, hid, nl, edge_index, edge_attr, n, nout=3):
        super().__init__()
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, hid), nn.GELU(), nn.Linear(hid, o))
        self.enc = mlp(nin, hid); self.dec = mlp(hid, nout); self.nout = nout
        self.convs = nn.ModuleList([GINEConv(mlp(hid, hid), edge_dim=3) for _ in range(nl)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(nl)])
        self.register_buffer("ei", edge_index, persistent=False)      # buffers follow model.to(device)
        self.register_buffer("ea", edge_attr, persistent=False)
        self.n = n

    def forward(self, xin):
        B = xin.shape[0]
        h = self.enc(xin.reshape(B * self.n, -1))
        ei = torch.cat([self.ei + b * self.n for b in range(B)], 1); ea = self.ea.repeat(B, 1)
        for conv, ln in zip(self.convs, self.norms):
            h = h + conv(ln(h), ei, ea)
        return self.dec(h).reshape(B, self.n, self.nout).permute(0, 2, 1)


class Setup:
    def __init__(self, kind, arch, level, device="cpu", solver="auto", proj="P", width=None, layers=None, vel="latlon"):
        """vel="cart": velocity carried as Cartesian components (h, Vx, Vy, Vz), 4 channels, as in the classical
        refinement study (the cart3d option of the CIME coupler); fluxes use the tangential speed at the target
        centroid. vel="latlon" (default): h, u, v as in round 4."""
        assert vel in ("latlon", "cart")
        self.kind, self.arch, self.level = kind, arch, level
        self.vel, self.C = vel, (4 if vel == "cart" else 3)
        self.dev = torch.device(device); self.proj_kind = proj; self.width, self.layers = width, layers
        dev = self.dev
        k = level
        if kind == "structured":
            self.src = ops.gauss_grid(32 * 2 ** k, 64 * 2 ** k)
            self.tgt = ops.gauss_grid(72 * 2 ** k, 144 * 2 ** k, (1 / 3) * ops.TWO_PI / (144 * 2 ** k))
            self.T = ops.Transfer(self.src, self.tgt)
            self.n, self.m = self.tgt.nlat * self.tgt.nlon, self.src.nlat * self.src.nlon
            self.area = self.tgt.area.ravel(); self.mu = np.repeat(self.tgt.mu_c, self.tgt.nlon)
            self.centers = sph(np.repeat(self.tgt.lat_c, self.tgt.nlon), np.tile(self.tgt.lam_c, self.tgt.nlat))
            Amu, Alam, Bmu, Blam = [torch.tensor(a, device=dev) for a in (self.T.Amu, self.T.Alam, self.T.Bmu, self.T.Blam)]
            sh_s, sh_t = (self.src.nlat, self.src.nlon), (self.tgt.nlat, self.tgt.nlon)

            def proj_t(Z, X):                       # Z [B,C,n], X [B,C,m]
                B, C = Z.shape[:2]; Z4 = Z.reshape(B, C, *sh_t); X4 = X.reshape(B, C, *sh_s)
                R = X4 - torch.einsum("ij,bcjk,lk->bcil", Amu, Z4, Alam)
                return (Z4 + torch.einsum("ij,bcjk,lk->bcil", Bmu, R, Blam)).reshape(B, C, -1)
            if proj == "P2":
                self.tP = SparseProjector(HOStructuredLU(self.src, self.tgt, factor=False).A2m, self.area, dev, solver)
                proj_t = self.tP.apply
            self.proj_t = proj_t
            self.fv2 = lambda x: np.stack([self.T.fv2(c.reshape(sh_s)).ravel() for c in x])
            self.project = lambda z, x: np.stack([self.T.project(z[c].reshape(sh_t), x[c].reshape(sh_s)).ravel() for c in range(len(z))])
            self.Aop = lambda y: np.stack([self.T.A(y[c].reshape(sh_t)).ravel() for c in range(len(y))])
        else:
            path = "data/umesh.pkl" if k == 0 else f"data/umesh_L{k}.pkl"
            S, Tm, O, moms, Lm = pickle.load(open(path, "rb"))
            self.S, self.Tm = S, Tm
            self.U = UTransfer(S, Tm, O, moms); build_fv2_fast(self.U)
            self.n, self.m = Tm.n, S.n; self.area = Tm.area; self.mu = Tm.mu; self.centers = Tm.center
            if proj == "P2":
                Aproj = HOUnstructured(S, Tm, O, moms, factor=False).A2m
            else:
                Aproj = self.U.A
            # 'lu' on CPU reproduces the round 4 projection exactly (same G, same splu)
            self.tP = SparseProjector(Aproj, Tm.area, dev, solver)
            self.proj_t = self.tP.apply
            self.fv2 = lambda x: fv2_fast(self.U, x.T).T
            self.project = lambda z, x: self.U.project(z.T, x.T).T
            self.Aop = lambda y: (self.U.A @ y.T).T
        self.w = self.area / self.area.sum()
        self._data = {}

    # ------------------------------------------------------------------ shallow water data at this level
    def swe(self, split):
        if split in self._data:
            return self._data[split]
        # unstructured truth grid: 512 x 1024 at level 0 (round 4), 512 2^k x 1024 2^k from level 1 on. The fixed
        # 512 x 1024 grid gives a heat flux truth error of about 1.8e-3 relative at levels 1 and 2 (bilinear lookup
        # at the quadrature points), comparable to the level 2 oracle floor; 1024 x 2048 gives 3.6e-4 (7 Dec check).
        self.truth_nl = 512 * 2 ** self.level
        tg = f"_tg{self.truth_nl}" if (self.kind == "unstructured" and self.level >= 1) else ""
        cache = f"data/swe_{self.kind}_L{self.level}_{split}" + ("_cart" if self.vel == "cart" else "") + tg + ".npz"
        if not os.path.exists(cache):
            D = np.load(f"data/{split}.npy")
            if self.kind == "structured":
                # spectral upsampling of the T85 state to an equiangular grid at least 3.5 times finer than the
                # target, then exact cell averages of that grid (the 128 x 256 data grid alone is coarser than the
                # level 1 target and would make the truth a piecewise constant copy of the data grid)
                NL = 512 * 2 ** self.level
                fine = ops.equiangular_grid(NL, 2 * NL)
                sht = th.RealSHT(128, 256, lmax=86, mmax=86, grid="equiangular").double()
                isht = th.InverseRealSHT(NL, 2 * NL, lmax=86, mmax=86, grid="equiangular").double()
                F2S, F2T = ops.Transfer(fine, self.src), ops.Transfer(fine, self.tgt)
                X, U, Fl = [], [], []
                la_f, lo_f = fine.lat_c[:, None], fine.lam_c[None, :]
                for d in D:
                    up = isht(sht(torch.tensor(d))).numpy()
                    ch = self._channels(up, la_f, lo_f)
                    X.append([F2S.W(f).ravel() for f in ch]); U.append([F2T.W(f).ravel() for f in ch])
                    F = an.fluxes3(up[0], up[1], up[2], fine.mu_c[:, None])
                    Fl.append([F2T.W(F[q]).ravel() for q in ["shf", "lhf", "u3"]])
                X, U = np.array(X), np.array(U)
            else:
                NL, NO = self.truth_nl, 2 * self.truth_nl
                sht = th.RealSHT(128, 256, lmax=86, mmax=86, grid="equiangular").double()
                isht = th.InverseRealSHT(NL, NO, lmax=86, mmax=86, grid="equiangular").double()
                mu_g = np.sin(np.linspace(np.pi / 2, -np.pi / 2, NL))[:, None]
                MS = averaging_matrix(self.S, NL, NO, refine=2 if self.level == 0 else 1)
                MT = averaging_matrix(self.Tm, NL, NO, refine=1 if self.level == 0 else 0)
                X, U, Fl = [], [], []
                la_g = np.linspace(np.pi / 2, -np.pi / 2, NL)[:, None]; lo_g = (np.arange(NO) * 2 * np.pi / NO)[None, :]
                for d in D:
                    up = isht(sht(torch.tensor(d))).numpy()
                    ch = self._channels(up, la_g, lo_g)
                    X.append([MS @ f.ravel() for f in ch]); U.append([MT @ f.ravel() for f in ch])
                    F = an.fluxes3(up[0], up[1], up[2], mu_g)
                    Fl.append([MT @ F[q].ravel() for q in ["shf", "lhf", "u3"]])
            tmp = f"{cache}.{os.getpid()}.tmp.npz"            # atomic: concurrent jobs may build the same cache
            np.savez(tmp, X=np.array(X), U=np.array(U), F=np.array(Fl)); os.replace(tmp, cache)
        z = dict(np.load(cache)); self._data[split] = z
        return z

    def _channels(self, up, la, lo):
        """Grid fields (h, u, v) -> the carried channels: unchanged, or (h, Vx, Vy, Vz)."""
        if self.vel == "latlon":
            return up
        h, u, v = up; sl, cl, so, co = np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)
        return np.stack([h, -u * so - v * sl * co, u * co - v * sl * so, v * cl * np.ones_like(u)])

    def fluxes(self, Y):
        """Bulk fluxes on the target cells from carried channels Y [C, n]."""
        if self.vel == "latlon":
            return an.fluxes3(Y[0], Y[1], Y[2], self.mu)
        r = self.centers.T                                          # unit centroid directions, [3, n]
        V = Y[1:4]; Vt = V - np.sum(V * r, axis=0, keepdims=True) * r
        return an.fluxes3(Y[0], np.sqrt(np.sum(Vt ** 2, axis=0)), 0.0, self.mu)

    # ------------------------------------------------------------------ model
    def swe_cat(self, splits):
        """Concatenation of several splits (e.g. diversified families from gen_diverse.py)."""
        if isinstance(splits, str):
            return self.swe(splits)
        ds = [self.swe(sp_) for sp_ in splits]
        return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}

    def build_model(self, seed=0, train_splits="train"):
        self.train_splits = train_splits
        tr = self.swe_cat(train_splits)
        Utr = tr["U"]; base = np.stack([self.fv2(x) for x in tr["X"]])
        self.mean = Utr.mean(axis=(0, 2)); self.std = Utr.std(axis=(0, 2)); self.res_std = (Utr - base).std(axis=(0, 2))
        self.base_tr = base
        torch.manual_seed(seed)
        k = self.level
        if self.arch == "sfno":
            self.grid = ops.gauss_grid(72 * 2 ** k, 144 * 2 ** k)
            self.gshape = (self.grid.nlat, self.grid.nlon)
            self.model = SFNO(img_size=self.gshape, grid="legendre-gauss", grid_internal="legendre-gauss", scale_factor=1,
                              in_chans=self.C + 1, out_chans=self.C, embed_dim=self.width or 32, num_layers=self.layers or 4,
                              use_mlp=False, pos_embed="none")
            self.mu_ch = np.repeat(self.grid.mu_c[:, None], self.grid.nlon, 1)
            if self.kind == "unstructured":
                gl, go = np.repeat(self.grid.lat_c, self.grid.nlon), np.tile(self.grid.lam_c, self.grid.nlat)
                self.V2G = barycentric_matrix(self.Tm.center, sph(gl, go))
                self.V2Gt = to_torch(self.V2G).to(self.dev)
                self.G2V = to_torch(grid_bilinear_matrix(self.grid.lat_c, self.grid.nlon, self.Tm.lat, self.Tm.lon)).to(self.dev)
            self.mu_ch_t = torch.tensor(self.mu_ch, dtype=torch.float32, device=self.dev)
        else:
            if self.kind == "structured":
                nl, no = self.tgt.nlat, self.tgt.nlon; edges = set()
                for i in range(nl):
                    for j in range(no):
                        for di, dj in [(0, 1), (1, -1), (1, 0), (1, 1)]:
                            ii, jj = i + di, (j + dj) % no
                            if ii < nl:
                                edges.add((i * no + j, ii * no + jj))
                e = np.array(sorted(edges))
            else:
                e = self.Tm.edges
            ei = np.concatenate([e, e[:, ::-1]]).T
            ea = edge_features(self.centers, ei, self.area.mean())
            self.static = np.concatenate([self.centers, (self.area / self.area.mean() - 1)[:, None]], 1)
            self.static_t = torch.tensor(self.static, dtype=torch.float32, device=self.dev)
            self.model = GNN(self.C + 4, self.width or 64, self.layers or 6, torch.tensor(ei, dtype=torch.long), ea, self.n, nout=self.C)
        self.model.to(self.dev)
        self.mean_t, self.std_t, self.res_std_t = [torch.tensor(a, device=self.dev)[None, :, None] for a in (self.mean, self.std, self.res_std)]
        return self.model

    def T_(self, a):
        """numpy or torch -> float64 tensor on the device."""
        return torch.as_tensor(a, dtype=torch.float64, device=self.dev)

    def fwd(self, base, X, constrained=True):
        base = self.T_(base); B = base.shape[0]
        nb = (base - self.mean_t) / self.std_t
        if self.arch == "sfno":
            if self.kind == "structured":
                g = nb.reshape(B, self.C, *self.gshape)
            else:
                g = torch.sparse.mm(self.V2Gt, nb.permute(2, 0, 1).reshape(self.n, -1)).reshape(*self.gshape, B, self.C).permute(2, 3, 0, 1)
            inp = torch.cat([g.float(), self.mu_ch_t[None, None].expand(B, 1, *self.gshape)], 1)
            d = self.model(inp).double()
            if self.kind == "structured":
                d = d.reshape(B, self.C, -1)
            else:
                d = torch.sparse.mm(self.G2V, d.permute(2, 3, 0, 1).reshape(-1, B * self.C)).reshape(self.n, B, self.C).permute(1, 2, 0)
        else:
            xin = torch.cat([nb.permute(0, 2, 1).float(), self.static_t[None].expand(B, -1, -1)], 2)
            d = self.model(xin).double()
        Z = base + d * self.res_std_t
        return self.proj_t(Z, self.T_(X)) if constrained else Z

    def project2(self, z, x):
        if not hasattr(self, "_ho"):
            self._ho = HOStructured(self.src, self.tgt) if self.kind == "structured" else HOUnstructured(self.S, self.Tm, self.U.O, (self.U.rows, self.U.cols, self.U.mom))
        if self.kind == "structured":
            st, ss = (self.tgt.nlat, self.tgt.nlon), (self.src.nlat, self.src.nlon)
            return np.stack([self._ho.project(z[c].reshape(st), x[c].reshape(ss)).ravel() for c in range(len(z))])
        return self._ho.project(z.T, x.T).T

    def load_weights(self, path, key=None):
        sd = torch.load(path, map_location=self.dev)
        self.model.load_state_dict(sd[key] if key else sd)
        self.model.eval()
