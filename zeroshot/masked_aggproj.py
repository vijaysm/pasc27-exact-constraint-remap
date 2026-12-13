"""[Setup copied from exp_masked.py] Experiment E3: cubed sphere source onto an ocean target culled by a land mask.

Pair: the Testbed B pair at level k (cubed sphere ne 16*2^k -> icosahedral Voronoi level 5+k, exact overlaps).
Target cells whose centre is on land are removed, so the target mesh has holes. Every remaining target cell is
still covered by source cells, but coastal source cells are only partly covered (fraction f_j < 1).

Maps on the ocean target (all from the Testbed B code, unchanged, applied to the culled overlap matrix):
  FV1                      first order conservative map
  FV2                      least squares gradients with Barth Jespersen limiter
  FV2 unlimited
Projections of FV2 (written here for a masked target; y = z + D^-1 C^T (C D^-1 C^T)^-1 (r - C z)):
  FV2+P (unmasked rhs)     C = A (piecewise constant aggregation), r = x: what the unmasked projection imposes,
                           namely that the ocean part of each source cell carries the whole cell integral
  FV2+P (masked)           C = A, r = f x: the ocean part carries the covered fraction of the cell mean
  FV2+P2 (unmasked rhs)    C = A2 (second order aggregation of Testbed B, built on the ocean mesh), r = x
  FV2+P2 (masked)          C = A2, r = integral of the unlimited source reconstruction over the ocean part,
                           divided by the source cell area (second order estimate of the true ocean integral)
  constraints are imposed on source cells with f_j > 1e-10 only (cells entirely under land drop out).
Limiters and learned components (networks trained on Testbed A meshes only, no retraining):
  FV2u+CAAS strict / extended, D1 learned limiter (five seeds); CAAS mass = integral of FV2 unlimited.

Metrics on the ocean target: relative L2 about the mean (all ocean cells, coastal cells, interior cells),
relative error of the global ocean integral against the exact one (sum of exact target cell integrals),
and the local defect max_j |C y - r_true|_j for the masked constraints.

Usage: MASK=caps|globe python3 exp_masked.py <k>    Writes results_masked_<mask>_L<k>.json
"""
import sys, json
import scipy.sparse.linalg as spla
from evalcore import *

k = int(sys.argv[1]); MASK = os.environ.get("MASK", "caps")
t0 = time.time()
S, T, O, (rows, cols, mom) = build_pair(k)


def land_caps(lat, lon):
    """Idealized continents: union of spherical caps (test mask, not geography)."""
    p = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    caps = [(0.6, 0.3, 0.55), (-0.3, 1.2, 0.45), (0.2, 3.6, 0.6), (-0.8, 4.8, 0.35), (1.3, 2.0, 0.3)]
    land = np.zeros(lat.shape, bool)
    for la, lo, r in caps:
        c = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        land |= p @ c > np.cos(r)
    return land


def land_globe(lat, lon):
    from global_land_mask import globe
    lo = np.degrees(lon); lo = np.where(lo > 180, lo - 360, lo)
    return globe.is_land(np.degrees(lat), lo)


land = {"caps": land_caps, "globe": land_globe}[MASK](T.lat, T.lon)
keep = ~land
# drop ocean cells that share no vertex with another ocean cell (isolated cells, as a mesh culling tool would);
# the second order reconstruction on the ocean mesh needs at least one neighbour
vmap = {}
for i, Pg in enumerate(T.polys):
    for v in np.round(Pg, 10):
        vmap.setdefault(tuple(v), []).append(i)
nbT = [set() for _ in range(T.n)]
for cells in vmap.values():
    for i in cells:
        nbT[i].update(cells)
n_isolated = 0
while True:
    iso = [i for i in np.flatnonzero(keep) if not any(keep[j] for j in nbT[i] if j != i)]
    if not iso:
        break
    keep[iso] = False; n_isolated += len(iso)
newidx = -np.ones(T.n, int); newidx[keep] = np.arange(keep.sum())
To = submesh(T, keep)
sel = keep[cols]
rows_o, cols_o, mom_o = rows[sel], newidx[cols[sel]], mom[sel]
O_o = sp.csr_matrix((np.asarray(O[rows_o, cols[sel]]).ravel(), (rows_o, cols_o)), shape=(S.n, To.n))
f = np.asarray(O_o.sum(1)).ravel() / S.area
act = f > 1e-10
coast_src = act & (f < 1 - 1e-10)
cover_t = np.asarray(O_o.sum(0)).ravel() / To.area
print(f"L{k} mask {MASK}: {n_isolated} isolated ocean cells dropped, target {T.n} -> {To.n} ocean cells ({100*land.mean():.1f}% land), source active {act.sum()}, "
      f"coastal {coast_src.sum()}, min f {f[act].min():.2e}, target coverage error {abs(cover_t-1).max():.1e} "
      f"({time.time()-t0:.0f}s)", flush=True)

P = MeshPair(S, To, O_o, (rows_o, cols_o, mom_o), proj=False)
H = HOUnstructured(S, To, O_o, (rows_o, cols_o, mom_o), factor=False)
U = P.U
coast_t = np.asarray((P.A @ sp.diags(coast_src.astype(float))).sum(1)).ravel() > 0   # ocean cells touching a coastal source cell
Dti = sp.diags(1 / To.area)


class Proj:
    """Projection onto {C_sel y = r_sel} (plus the global ocean integral when only a subset of source cells is
    constrained). sel: source cells with f_j >= tau. Returns None from __call__ if the Gram matrix is singular."""
    def __init__(self, C, tau=None):
        self.sel = act if tau is None else (f >= tau)
        Cs = C[self.sel].tocsr()
        self.glob = tau is not None
        if self.glob:
            Cs = sp.vstack([Cs, sp.csr_matrix(To.area[None, :] / To.area.sum())]).tocsr()
        self.C = Cs
        try:
            self.lu = spla.splu((Cs @ Dti @ Cs.T).tocsc())
        except RuntimeError:
            self.lu = None
        self.CtD = (Dti @ Cs.T).tocsr()
        self.n = Cs.shape[0]

    def __call__(self, z, r):
        if self.lu is None:
            return None
        rr = r[self.sel]
        if self.glob:
            rr = np.append(rr, (S.area[act] @ r[act]) / To.area.sum())
        return z + self.CtD @ self.lu.solve(rr - self.C @ z)


TAU = 0.5
PA, PA2 = Proj(U.A), Proj(H.A2m)
PAt, PA2t = Proj(U.A, TAU), Proj(H.A2m, TAU)
PA2x = {t_: Proj(H.A2m, t_) for t_ in (0.1, 0.9)}                    # sensitivity to the threshold, P2 only
proj_info = {nm: dict(n_constraints=int(p_.n), singular=p_.lu is None) for nm, p_ in
             (("P", PA), ("P2", PA2), ("P tau", PAt), ("P2 tau", PA2t))}
print(f"  projections factored ({time.time()-t0:.0f}s): {proj_info}", flush=True)

# ---- agglomerated constraints (aggproj.py): merge ocean parts smaller than tau x their dominant target cell ----
from aggproj import groups, AggProj, gram_cond_estimate
e_ocean = f * S.area * act
agg = {}
agg_info = {}
for tau_a in (0.5, 1.0, 2.0):
    gid, ng, nsmall = groups(O_o, e_ocean, To.area, tau_a)
    agg[tau_a] = (AggProj(U.A, S.area, gid, ng, To.area), AggProj(H.A2m, S.area, gid, ng, To.area))
    agg_info[str(tau_a)] = {"n_constraints": ng, "n_small": nsmall, "singular": agg[tau_a][1].lu is None,
                            "gram_P2": gram_cond_estimate(agg[tau_a][1].C, To.area)}
    print(f"  agg tau {tau_a}: {agg_info[str(tau_a)]}", flush=True)


def ocean_recon_mean(x):
    g = np.stack([Gm @ x for Gm in U.Gop], -1)
    val = x[U.rows] + np.einsum("pd,pd->p", g[U.rows], U.ov_off)
    return np.bincount(U.rows, weights=U.ovarea * val, minlength=S.n) / S.area


w = To.area / To.area.sum()
res = {"level": k, "mask": MASK, "n_tgt": To.n, "agg": agg_info,
       "global_land_mask_version": __import__("importlib.metadata").metadata.version("global-land-mask") if MASK == "globe" else None,
       "fields": {}}
for name, fun in all_fields().items():
    ref = 1 if k <= 1 else 0
    x = an.unstructured_avg(S, fun, refine=ref + 1); yt = an.unstructured_avg(To, fun, refine=ref)
    r1, r2 = f * x, ocean_recon_mean(x)
    z2 = P.fv2(x)
    out = {"FV1": P.fv1(x), "FV2": z2, f"FV2+P2 (masked, f>={TAU})": PA2t(z2, r2)}
    for tau_a, (pa, pa2) in agg.items():
        out[f"FV2+P agg{tau_a}"] = pa(z2, r1); out[f"FV2+P2 agg{tau_a}"] = pa2(z2, r2)
    out = {m_: y for m_, y in out.items() if y is not None}
    true_int = float(To.area @ yt)
    rec = {}
    for m_, y in out.items():
        e = errs(y, yt, w)
        e["l2_coast"] = errs(y[coast_t], yt[coast_t], w[coast_t] / w[coast_t].sum())["l2"]
        e["global_rel"] = float(abs(To.area @ y - true_int) / abs(true_int))
        e["over_under"] = float((max(0.0, y.max() - x.max()) + max(0.0, x.min() - y.min())) / (x.max() - x.min()))
        rec[m_] = e
    res["fields"][name] = rec
    print(f"  {name:7s} " + " ".join(f"{m_} {rec[m_]['l2']:.2e}" for m_ in out), flush=True)
json.dump(res, open(os.path.join(HERE, f"results_masked_agg_{MASK}_L{k}.json"), "w"), indent=1)
print(f"done {time.time()-t0:.0f}s")
