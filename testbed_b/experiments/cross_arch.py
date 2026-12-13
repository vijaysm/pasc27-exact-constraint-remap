"""Cross architecture runs.
  python cross_arch.py gnn_structured     GNN (PyG GINEConv) on the structured pair of S1 (Gauss cells 32x64 -> 72x144)
  python cross_arch.py sfno_unstructured  SFNO on the unstructured pair of S1u (cubed sphere -> Voronoi) through an
                                          intermediate 72x144 Gauss grid (input interpolated to the grid, correction
                                          interpolated back to Voronoi cells, then the projection)
Training budgets match the original runs in optimizer steps: GNN 20 epochs x batch 4, SFNO 40 epochs x batch 8
(both 1440 steps on 288 training snapshots). Only the constrained (+P) variants are trained.
"""
import json, os, pickle, sys, time, numpy as np, torch, torch.nn as nn
from scipy.spatial import ConvexHull, cKDTree
import scipy.sparse as sp
from torch_geometric.nn import GINEConv
from torch_harmonics.examples.models import SphericalFourierNeuralOperator as SFNO
import ops
from umesh import UTransfer, build_fv2_fast, fv2_fast, _gnomonic_basis

MODE = sys.argv[1]
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
RHO_CP_CH = ops.RHO_CP_CH


def sph(lat, lon):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def flux(Y, mu):
    speed = np.sqrt(Y[1] ** 2 + Y[2] ** 2 + 1.0)
    return RHO_CP_CH * speed * (288.0 + 0.05 * (Y[0] - 1.0e4) - (300.0 - 30.0 * mu ** 2)), 1.44e-3 * speed ** 2


class GNN(nn.Module):
    def __init__(self, nin, hid, nl, edge_index, edge_attr, n):
        super().__init__()
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, hid), nn.GELU(), nn.Linear(hid, o))
        self.enc = mlp(nin, hid); self.dec = mlp(hid, 3)
        self.convs = nn.ModuleList([GINEConv(mlp(hid, hid), edge_dim=3) for _ in range(nl)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(nl)])
        self.ei, self.ea, self.n = edge_index, edge_attr, n

    def forward(self, xin):
        B = xin.shape[0]
        h = self.enc(xin.reshape(B * self.n, -1))
        ei = torch.cat([self.ei + b * self.n for b in range(B)], 1); ea = self.ea.repeat(B, 1)
        for conv, ln in zip(self.convs, self.norms):
            h = h + conv(ln(h), ei, ea)
        return self.dec(h).reshape(B, self.n, 3).permute(0, 2, 1)


def edge_features(centers, ei, area_mean):
    sp_ = np.sqrt(area_mean); f = []
    for a, b in ei.T:
        e1, e2 = _gnomonic_basis(centers[b]); d = centers[a] - centers[b]
        f.append([d @ e1 / sp_, d @ e2 / sp_, np.linalg.norm(d) / sp_])
    return torch.tensor(np.array(f), dtype=torch.float32)


def barycentric_matrix(src_pts, tgt_pts):
    hull = ConvexHull(src_pts); tri = hull.simplices
    tc = src_pts[tri].mean(1); tc /= np.linalg.norm(tc, axis=1, keepdims=True)
    _, cand = cKDTree(tc).query(tgt_pts, k=12)
    rows, cols, vals = [], [], []
    for j, p in enumerate(tgt_pts):
        for t in cand[j]:
            w = np.linalg.solve(src_pts[tri[t]].T, p)
            if np.all(w >= -1e-12):
                w /= w.sum(); rows += [j] * 3; cols += list(tri[t]); vals += list(w); break
        else:
            raise RuntimeError("no triangle")
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(tgt_pts), len(src_pts)))


def grid_bilinear_matrix(lat_nodes, nlon, lat, lon):
    """Scattered bilinear interpolation from a lat-lon node grid (lat descending, lon from 0)."""
    nlat = len(lat_nodes); dl = 2 * np.pi / nlon
    rows, cols, vals = [], [], []
    for k, (ph, la) in enumerate(zip(lat, lon)):
        if ph >= lat_nodes[0]:
            i0, w = 0, 0.0
        elif ph <= lat_nodes[-1]:
            i0, w = nlat - 2, 1.0
        else:
            i0 = np.searchsorted(-lat_nodes, -ph) - 1; w = (lat_nodes[i0] - ph) / (lat_nodes[i0] - lat_nodes[i0 + 1])
        x = la / dl; j0 = int(np.floor(x)) % nlon; t = x - np.floor(x); j1 = (j0 + 1) % nlon
        for ii, jj, ww in [(i0, j0, (1 - w) * (1 - t)), (i0, j1, (1 - w) * t), (i0 + 1, j0, w * (1 - t)), (i0 + 1, j1, w * t)]:
            rows.append(k); cols.append(ii * nlon + jj); vals.append(ww)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(lat), nlat * nlon))


def train(model_fwd, params, base_tr, Xtr, Utr, std, w, epochs, bs):
    opt = torch.optim.Adam(params, lr=2e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    sd = torch.tensor(std).reshape(1, 3, *([1] * (Utr.ndim - 2))); Ut = torch.tensor(Utr); n = len(Xtr)
    for ep in range(epochs):
        perm = np.random.permutation(n); tot = 0.0
        for b in range(0, n, bs):
            idx = perm[b:b + bs]
            Y = model_fwd(base_tr[idx], Xtr[idx])
            loss = (w * ((Y - Ut[idx]) / sd) ** 2).reshape(len(idx), 3, -1).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  epoch {ep} loss {tot/n:.4e}", flush=True)


def to_torch(m):
    c = m.tocoo(); c.sum_duplicates(); c.eliminate_zeros()
    return torch.sparse_coo_tensor(np.vstack([c.row, c.col]), c.data.astype(np.float64), c.shape).coalesce()


def timeit(fn, reps=30):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def paired_stats(a, b):
    rel = (1 - np.array(b) / np.array(a)).reshape(-1, 8); rng = np.random.default_rng(0)
    boots = [rel[rng.integers(0, len(rel), len(rel))].mean() for _ in range(5000)]
    return {"mean_rel_reduction": float(rel.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "win_fraction": float((np.array(b) < np.array(a)).mean())}


t0 = time.time()
res = {"mode": MODE}
# =============================================================================== GNN on structured pair
if MODE == "gnn_structured":
    fine = ops.equiangular_grid(128, 256); src = ops.gauss_grid(32, 64); tgt = ops.gauss_grid(72, 144, (1 / 3) * ops.TWO_PI / 144)
    T = ops.Transfer(src, tgt); F2S, F2T = ops.Transfer(fine, src), ops.Transfer(fine, tgt)
    data = {}
    for s in ["train", "test", "ood"]:
        cache = f"data/s_{s}.npz"
        if not os.path.exists(cache):
            D = np.load(f"data/{s}.npy")
            X = np.stack([[F2S.W(f) for f in d] for d in D]); U = np.stack([[F2T.W(f) for f in d] for d in D])
            Ft = np.stack([[F2T.W(q) for q in ops.fluxes(d[0], d[1], d[2], fine.mu_c)] for d in D])
            np.savez(cache, X=X, U=U, Ft=Ft)
        data[s] = dict(np.load(cache))
    n = tgt.nlat * tgt.nlon
    centers = sph(np.repeat(tgt.lat_c, tgt.nlon), np.tile(tgt.lam_c, tgt.nlat))
    edges = set()
    for i in range(tgt.nlat):
        for j in range(tgt.nlon):
            for di, dj in [(0, 1), (1, -1), (1, 0), (1, 1)]:
                ii, jj = i + di, (j + dj) % tgt.nlon
                if ii < tgt.nlat:
                    edges.add((i * tgt.nlon + j, ii * tgt.nlon + jj))
    e = np.array(sorted(edges)); ei = np.concatenate([e, e[:, ::-1]]).T
    area = tgt.area.ravel()
    eattr = edge_features(centers, ei, area.mean())
    static = np.concatenate([centers, (area / area.mean() - 1)[:, None]], 1)
    fv2 = lambda x: np.stack([T.fv2(c) for c in x])
    Xtr, Utr = data["train"]["X"], data["train"]["U"]
    base_tr = np.stack([fv2(x) for x in Xtr])
    mean = Utr.mean(axis=(0, 2, 3)); std = Utr.std(axis=(0, 2, 3)); rs = torch.tensor((Utr - base_tr).std(axis=(0, 2, 3)))[None, :, None, None]
    Amu, Alam, Bmu, Blam = [torch.tensor(m) for m in (T.Amu, T.Alam, T.Bmu, T.Blam)]
    proj = lambda Z, X: Z + torch.einsum("ij,bcjk,lk->bcil", Bmu, X - torch.einsum("ij,bcjk,lk->bcil", Amu, Z, Alam), Blam)
    torch.manual_seed(0)
    model = GNN(7, 64, 6, torch.tensor(ei, dtype=torch.long), eattr, n)

    def fwd(base, X):
        nb = ((base - mean[None, :, None, None]) / std[None, :, None, None]).reshape(len(base), 3, n)
        xin = np.concatenate([nb.transpose(0, 2, 1), np.repeat(static[None], len(base), 0)], 2)
        d = model(torch.tensor(xin, dtype=torch.float32)).double().reshape(len(base), 3, tgt.nlat, tgt.nlon)
        return proj(torch.tensor(base) + d * rs, torch.tensor(X))
    w = torch.tensor(tgt.area / tgt.area.sum())
    t1 = time.time(); train(fwd, model.parameters(), base_tr, Xtr, Utr, std, w, int(os.environ.get("EPOCHS", 20)), 4); model.eval()
    res["train_seconds"] = round(time.time() - t1, 1); res["params"] = int(sum(p.numel() for p in model.parameters()))
    torch.save(model.state_dict(), "gnn_structured.pt")
    aw = tgt.area / tgt.area.sum()
    for s in ["test", "ood"]:
        X, U, Ft = data[s]["X"], data[s]["U"], data[s]["Ft"]
        e_base, e_l = [], []
        for i in range(len(X)):
            b = fv2(X[i]); bp = np.stack([T.project(b[k], X[i][k]) for k in range(3)])
            with torch.no_grad():
                y = fwd(b[None], X[i][None])[0].numpy()
            for Y, L in [(bp, e_base), (y, e_l)]:
                shf, _ = flux(Y, tgt.mu_c[:, None])
                m = np.sum(aw * Ft[i][0])
                L.append(float(np.sqrt(np.sum(aw * (shf - Ft[i][0]) ** 2) / np.sum(aw * (Ft[i][0] - m) ** 2))))
            if i == 0 and s == "test":
                res["cons_cell_rel"] = float(max(np.abs(T.A(y[k]) - X[i][k]).max() / np.abs(X[i][k] - X[i][k].mean()).max() for k in range(3)))
        res[s] = {"FV2+P_shf": float(np.mean(e_base)), "learned_shf": float(np.mean(e_l)), "paired": paired_stats(e_base, e_l)}
        print(s, res[s], flush=True)
    x = data["test"]["X"][0]; b = fv2(x)
    with torch.no_grad():
        res["inference_seconds"] = timeit(lambda: fwd(b[None], x[None]))
# =============================================================================== SFNO on unstructured pair
elif MODE == "sfno_unstructured":
    S, Tm, O, moms, Lm = pickle.load(open("data/umesh.pkl", "rb"))
    U = UTransfer(S, Tm, O, moms); build_fv2_fast(U)
    data = {s: dict(np.load(f"data/u_{s}.npz")) for s in ["train", "test", "ood"]}
    grid = ops.gauss_grid(72, 144)
    glat, glon = np.repeat(grid.lat_c, 144), np.tile(grid.lam_c, 72)
    V2G = barycentric_matrix(Tm.center, sph(glat, glon))                     # Voronoi cells -> grid nodes
    G2V = grid_bilinear_matrix(grid.lat_c, 144, Tm.lat, Tm.lon)              # grid nodes -> Voronoi cells
    fv2 = lambda x: fv2_fast(U, x.T).T
    Xtr, Utr = data["train"]["X"], data["train"]["U"]
    base_tr = np.stack([fv2(x) for x in Xtr])
    mean = Utr.mean(axis=(0, 2)); std = Utr.std(axis=(0, 2)); rs = torch.tensor((Utr - base_tr).std(axis=(0, 2)))[None, :, None]
    At, AtD = to_torch(U.A), to_torch(U.AtD)
    Ginv = torch.tensor(np.linalg.inv(U.G.toarray()))
    G2Vt = to_torch(G2V)

    def proj(Z, X):
        B = Z.shape[0]; Zf = Z.permute(2, 0, 1).reshape(Tm.n, -1)
        R = X.permute(2, 0, 1).reshape(S.n, -1) - torch.sparse.mm(At, Zf)
        return (Zf + torch.sparse.mm(AtD, Ginv @ R)).reshape(Tm.n, B, 3).permute(1, 2, 0)
    torch.manual_seed(0)
    model = SFNO(img_size=(72, 144), grid="legendre-gauss", grid_internal="legendre-gauss", scale_factor=1, in_chans=4,
                 out_chans=3, embed_dim=32, num_layers=4, use_mlp=False, pos_embed="none")
    mu_ch = np.repeat(grid.mu_c[:, None], 144, 1)

    def fwd(base, X):
        B = len(base)
        nb = (base - mean[None, :, None]) / std[None, :, None]                          # B,3,nv
        g = (V2G @ nb.transpose(2, 0, 1).reshape(Tm.n, -1)).reshape(72, 144, B, 3).transpose(2, 3, 0, 1)
        inp = torch.tensor(np.concatenate([g, np.repeat(mu_ch[None, None], B, 0)], 1), dtype=torch.float32)
        dg = model(inp).double()                                                         # B,3,72,144
        dv = torch.sparse.mm(G2Vt, dg.permute(2, 3, 0, 1).reshape(72 * 144, -1)).reshape(Tm.n, B, 3).permute(1, 2, 0)
        return proj(torch.tensor(base) + dv * rs, torch.tensor(X))
    w = torch.tensor(Tm.area / Tm.area.sum())
    t1 = time.time(); train(fwd, model.parameters(), base_tr, Xtr, Utr, std, w, int(os.environ.get("EPOCHS", 40)), 8); model.eval()
    res["train_seconds"] = round(time.time() - t1, 1); res["params"] = int(sum(p.numel() for p in model.parameters()))
    torch.save(model.state_dict(), "sfno_unstructured.pt")
    aw = Tm.area / Tm.area.sum()
    for s in ["test", "ood"]:
        X, Ut, Ft = data[s]["X"], data[s]["U"], data[s]["Ft"]
        e_base, e_l = [], []
        for i in range(len(X)):
            b = fv2(X[i]); bp = U.project(b.T, X[i].T).T
            with torch.no_grad():
                y = fwd(b[None], X[i][None])[0].numpy()
            for Y, L in [(bp, e_base), (y, e_l)]:
                shf, _ = flux(Y, Tm.mu)
                m = np.sum(aw * Ft[i][0])
                L.append(float(np.sqrt(np.sum(aw * (shf - Ft[i][0]) ** 2) / np.sum(aw * (Ft[i][0] - m) ** 2))))
            if i == 0 and s == "test":
                res["cons_cell_rel"] = float(max(np.abs(U.A @ y[k] - X[i][k]).max() / np.abs(X[i][k] - X[i][k].mean()).max() for k in range(3)))
        res[s] = {"FV2+P_shf": float(np.mean(e_base)), "learned_shf": float(np.mean(e_l)), "paired": paired_stats(e_base, e_l)}
        print(s, res[s], flush=True)
    x = data["test"]["X"][0]; b = fv2(x)
    with torch.no_grad():
        res["inference_seconds"] = timeit(lambda: fwd(b[None], x[None]))
print(json.dumps(res, indent=1))
json.dump(res, open(f"results_{MODE}{os.environ.get('TAG', '')}.json", "w"), indent=1)
print("total", round(time.time() - t0), "s")
