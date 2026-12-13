"""Evaluation of a trained learned operator (library form of learned_eval.py, device aware, no side effects).

evaluate(s) returns the same record as learned_eval.py for one model, plus per snapshot errors so that several seeds
can be pooled later. Differences to learned_eval.py: P2 (classical, post hoc) uses HOStructuredLU instead of the CG
prototype on the structured pair (agree to about 3e-13), and the model runs on s.dev.
"""
import time, numpy as np, torch
import analytic as an
from hoproj import HOStructuredLU, HOUnstructured

FL = ["shf", "lhf", "u3"]
METHODS = ["FV2", "FV2+P", "FV2+P2", "learned", "learned+P2", "oracle"]


def rel(Y, Yt, w):
    m = np.sum(w * Yt)
    return float(np.sqrt(np.sum(w * (Y - Yt) ** 2) / np.sum(w * (Yt - m) ** 2)))


def paired(a, b, per_run=8, nboot=5000):
    a, b = np.array(a), np.array(b); r = (1 - b / a).reshape(-1, per_run); g = np.random.default_rng(0)
    bo = [r[g.integers(0, len(r), len(r))].mean() for _ in range(nboot)]
    return {"mean": float(r.mean()), "ci95": [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))], "win": float((b < a).mean())}


def with_fluxes_ll(sf):
    def f(la, lo):
        h, u, v = sf(la, lo)
        F = an.fluxes3(h, u, v, np.sin(la))
        return np.stack([h, u, v, F["shf"], F["lhf"], F["u3"]])
    return f


def with_fluxes_cart(sf):
    """h, Cartesian velocity (Vx, Vy, Vz) and the fluxes at quadrature points (as refine_study.with_fluxes)."""
    def f(la, lo):
        h, u, v = sf(la, lo)
        F = an.fluxes3(h, u, v, np.sin(la))
        sl, cl, so, co = np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)
        return np.stack([h, -u * so - v * sl * co, u * co - v * sl * so, v * cl, F["shf"], F["lhf"], F["u3"]])
    return f


class P2Post:
    """Classical P2 applied post hoc (numpy, sparse LU)."""

    def __init__(self, s):
        self.s = s
        if s.kind == "structured":
            self.h = HOStructuredLU(s.src, s.tgt)
        else:
            self.h = HOUnstructured(s.S, s.Tm, s.U.O, (s.U.rows, s.U.cols, s.U.mom))

    def __call__(self, z, x):
        s = self.s
        if s.kind == "structured":
            st, ss = (s.tgt.nlat, s.tgt.nlon), (s.src.nlat, s.src.nlon)
            return np.stack([self.h.project(z[c].reshape(st), x[c].reshape(ss)).ravel() for c in range(len(z))])
        return self.h.project(z.T, x.T).T


def _predict(s, b, x):
    with torch.no_grad():
        y = s.fwd(b[None], x[None])[0].cpu().numpy(); zr = s.fwd(b[None], x[None], constrained=False)[0].cpu().numpy()
    return y, zr


def evaluate(s, splits=("test", "ood"), analytic=True, sfuns=None, timing=True):
    p2 = P2Post(s); s.model.eval()
    rec = {"swe": {}, "analytic": {}, "per_snapshot": {}}
    for split in splits:
        d = s.swe(split); E = {m: {f: [] for f in FL} for m in METHODS}
        for i in range(len(d["X"])):
            x = d["X"][i]; b = s.fv2(x); y, zr = _predict(s, b, x)
            for m, Y in [("FV2", b), ("FV2+P", s.project(b, x)), ("FV2+P2", p2(b, x)), ("learned", y), ("learned+P2", p2(zr, x)),
                         ("oracle", d["U"][i])]:
                F = s.fluxes(Y)
                for j, f in enumerate(FL):
                    E[m][f].append(rel(F[f], d["F"][i][j], s.w))
        rec["swe"][split] = {f: dict({m: float(np.mean(E[m][f])) for m in E}, paired=paired(E["FV2+P"][f], E["learned"][f]),
                                     paired_vs_FV2=paired(E["FV2"][f], E["learned"][f]),
                                     paired_vs_FV2P2=paired(E["FV2+P2"][f], E["learned"][f])) for f in FL}
        rec["per_snapshot"][split] = E
    if analytic:
        for name, sf in (sfuns or {}).items():
            ff = with_fluxes_ll(sf) if s.vel == "latlon" else with_fluxes_cart(sf); lev = s.level; C = s.C
            if s.kind == "structured":
                X = an.structured_avg(s.src, ff, nq=4)[:C].reshape(C, -1); Yt = an.structured_avg(s.tgt, ff, nq=4).reshape(C + 3, -1)
            else:
                X = an.unstructured_avg(s.S, ff, refine=2 - min(lev, 1))[:C]; Yt = an.unstructured_avg(s.Tm, ff, refine=1 - min(lev, 1))
            b = s.fv2(X); y, zr = _predict(s, b, X); r = {}
            for m, Y in [("FV2", b), ("FV2+P", s.project(b, X)), ("FV2+P2", p2(b, X)), ("learned", y), ("learned+P2", p2(zr, X)),
                         ("oracle", Yt[:C])]:
                F = s.fluxes(Y)
                r[m] = {f: rel(F[f], Yt[C + j], s.w) for j, f in enumerate(FL)}
                r[m]["h"] = rel(Y[0], Yt[0], s.w)
            r["learned"]["cons_cell"] = float(np.abs(s.Aop(y) - X).max() / np.abs(X - X.mean(1, keepdims=True)).max())
            rec["analytic"][name] = r
    if timing:
        x = s.swe("test")["X"][0]; b = s.fv2(x); sync = torch.cuda.synchronize if s.dev.type == "cuda" else (lambda: None)
        with torch.no_grad():
            s.fwd(b[None], x[None]); sync(); ts = []
            for _ in range(10):
                t = time.perf_counter(); s.fwd(b[None], x[None]); sync(); ts.append(time.perf_counter() - t)
        rec["inference_seconds"] = float(np.median(ts))
    rec["n_src"], rec["n_tgt"] = s.m, s.n
    return rec
