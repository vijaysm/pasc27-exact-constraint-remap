"""Helpers shared by cross_arch.py and learned.py (no top level side effects)."""
import numpy as np, torch
import scipy.sparse as sp
from scipy.spatial import ConvexHull, cKDTree
from umesh import _gnomonic_basis
import torch.nn as nn
from torch_geometric.nn import GINEConv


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


def to_torch(m):
    c = m.tocoo(); c.sum_duplicates(); c.eliminate_zeros()
    return torch.sparse_coo_tensor(np.vstack([c.row, c.col]), c.data.astype(np.float64), c.shape).coalesce()


