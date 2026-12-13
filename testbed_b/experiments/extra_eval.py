"""Stage 3 evaluations of trained models (no training): scale split, roughness sweep, repeated round trip.

For each --tags run (experiments/runs/<tag>/model.pt + train.json, as written by train_gpu.py; structured pair only):
  scale     error spectra on the target Gauss grid (torch-harmonics RealSHT, power per total wavenumber l) for the
            analytic TC2 and RH4 states and the first --nscale test snapshots: heat flux error of the learned map and of
            FV2+P2, the learned correction d = y - (FV2+P2) and the true correction t - (FV2+P2). Split at
            l_s = nlat_src - 1 (the largest degree the source grid resolves). The conditional mean explanation predicts
            that for TC2 (almost no true energy above l_s) most of the learned excess error is energy the network adds
            above l_s. Cell averages are treated as point values at the cell centres (same for every method).
  sweep     paired heat flux gains (learned against FV2+P2, eval_lib.paired) on every data/sweep_p<p>_test.npy present
            (gen_extra.py slope), to plot gain against spectral slope p.
  roundtrip x_{n+1} = A F(x_n) with F the forward map (learned GNN+P2, or FV2+P2) and A the conservative aggregation of
            the target cells onto the source cells (first order conservative map back, as for ocean to atmosphere fluxes).
            Recorded at n in --cycles: h drift |x_n - x_0| / std(x_0) on the source grid, relative change of the global
            h integral, h extrema relative to those of x_0, and the heat flux error of F(x_n) against the truth of the
            unchanged state. Note: if F satisfied A F(x) = x exactly (first order projection P) the round trip would be
            the identity, so the test is informative for P2 (whose constraint is the second order aggregation A2) and
            for the unconstrained part of the learned map. A static state remapped many times is the repeated remap test
            of Mahadevan et al. (2022, GMD); a coupled model also evolves the state between transfers.
Writes results/extra/<tag>.json (merged over calls).
Usage (from experiments/): python extra_eval.py --tags s1_gnn_structured_L2_w64_P2_cart_s0 --what scale sweep roundtrip
"""
import argparse, glob, json, os, re, time, numpy as np, torch
import torch_harmonics as th
import analytic as an, refine_study as rs, eval_lib as el
from learned import Setup

p = argparse.ArgumentParser()
p.add_argument("--tags", nargs="+", required=True)
p.add_argument("--what", nargs="+", default=["scale", "sweep", "roundtrip"])
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--nscale", type=int, default=8, help="test snapshots for the scale split (first snapshot of each run)")
p.add_argument("--nround", type=int, default=4, help="test snapshots for the round trip (first snapshot of runs 0..)")
p.add_argument("--cycles", nargs="+", type=int, default=[1, 2, 5, 10, 20, 50, 100, 200])
p.add_argument("--runs-dir", default="runs")
a = p.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "extra"); os.makedirs(OUT, exist_ok=True)
FL = el.FL


def load(tag):
    meta = json.load(open(os.path.join(a.runs_dir, tag, "train.json")))
    assert meta["kind"] == "structured", "scale split and round trip are written for the structured pair"
    s = Setup(meta["kind"], meta["arch"], meta["level"], device=a.device, solver=meta.get("solver", "auto"), proj=meta["proj"],
              width=meta.get("width"), layers=meta.get("layers"), vel=meta.get("vel", "latlon"))
    sp = meta.get("train_splits", "train").split(",")
    s.build_model(seed=meta["seed"], train_splits=sp if len(sp) > 1 else sp[0])
    s.model.load_state_dict(torch.load(os.path.join(a.runs_dir, tag, "model.pt"), map_location=s.dev)); s.model.eval()
    return s, meta


def learned(s, x):
    b = s.fv2(x)
    with torch.no_grad():
        return s.fwd(b[None], x[None])[0].cpu().numpy()


def analytic_case(s, name):
    ff = el.with_fluxes_ll(rs.rescaled_state_fun(name)) if s.vel == "latlon" else el.with_fluxes_cart(rs.rescaled_state_fun(name))
    C = s.C
    X = an.structured_avg(s.src, ff, nq=4)[:C].reshape(C, -1); Yt = an.structured_avg(s.tgt, ff, nq=4).reshape(C + 3, -1)
    return X, Yt[:C], Yt[C:]


def spectrum(sht, f, shape):
    c = sht(torch.tensor(f.reshape(shape)))                         # [l, m]
    pw = c.abs() ** 2; pw[:, 1:] *= 2                               # m > 0 counted twice (real field)
    return pw.sum(1).numpy()


def scale(s):
    nl, no = s.tgt.nlat, s.tgt.nlon; shape = (nl, no); ls = s.src.nlat - 1
    sht = th.RealSHT(nl, no, grid="legendre-gauss").double()
    p2 = el.P2Post(s); cases = {}
    for nm in an.STATES:
        X, U, Ft = analytic_case(s, nm); cases[nm] = (X, Ft)
    d = s.swe("test")
    for i in range(0, min(len(d["X"]), 8 * a.nscale), 8):
        cases[f"test{i}"] = (d["X"][i], np.array(d["F"][i]))
    r = {"l_split": ls, "lmax": nl - 1}
    for nm, (X, Ft) in cases.items():
        b = s.fv2(X); yc = p2(b, X); yl = learned(s, X)
        Fc, Fl_ = s.fluxes(yc), s.fluxes(yl)
        f0 = Ft[0] - np.sum(s.w * Ft[0])                            # heat flux (shf) anomaly of the truth
        S = {"truth": spectrum(sht, f0, shape), "err_classical": spectrum(sht, Fc["shf"] - Ft[0], shape),
             "err_learned": spectrum(sht, Fl_["shf"] - Ft[0], shape), "corr_learned": spectrum(sht, Fl_["shf"] - Fc["shf"], shape),
             "corr_true": spectrum(sht, Ft[0] - Fc["shf"], shape)}
        lo = lambda v: float(v[:ls + 1].sum()); hi = lambda v: float(v[ls + 1:].sum()); tot = float(S["truth"].sum())
        r[nm] = {"rel_err_classical": float(np.sqrt(S["err_classical"].sum() / tot)), "rel_err_learned": float(np.sqrt(S["err_learned"].sum() / tot)),
                 **{f"{q}_{band}": f(S[q]) / tot for q in S for band, f in (("lo", lo), ("hi", hi))},
                 "spectra": {q: [float(v) for v in S[q]] for q in S}}
        q = r[nm]
        print(f"  scale {nm}: err C {q['rel_err_classical']:.4f} L {q['rel_err_learned']:.4f} | above l={ls}: "
              f"truth {q['truth_hi']:.2e} errC {q['err_classical_hi']:.2e} errL {q['err_learned_hi']:.2e} "
              f"corrL {q['corr_learned_hi']:.2e} corrT {q['corr_true_hi']:.2e} | below: errC {q['err_classical_lo']:.2e} errL {q['err_learned_lo']:.2e}", flush=True)
    return r


def sweep(s):
    sp = sorted(os.path.basename(f)[:-4] for f in glob.glob("data/sweep_p*_test.npy"))
    if not sp:
        print("  sweep: no data/sweep_p*_test.npy (run gen_extra.py slope)"); return {}
    rec = el.evaluate(s, splits=sp, analytic=False, timing=False); r = {}
    for split in sp:
        pv = float(re.search(r"sweep_p([0-9.]+)_test", split).group(1)); g = rec["swe"][split]
        r[split] = {"p": pv, **{f: {"learned": g[f]["learned"], "FV2+P2": g[f]["FV2+P2"], "paired_vs_FV2P2": g[f]["paired_vs_FV2P2"]} for f in FL}}
        print(f"  sweep p={pv:g}: shf gain vs FV2+P2 {g['shf']['paired_vs_FV2P2']['mean']:+.3f} CI {g['shf']['paired_vs_FV2P2']['ci95']}", flush=True)
    return r


def roundtrip(s):
    p2 = el.P2Post(s); cyc = sorted(set(a.cycles)); N = cyc[-1]
    fwd = {"FV2+P2": lambda x: p2(s.fv2(x), x), "learned": lambda x: learned(s, x)}
    back = s.Aop                                                    # conservative aggregation of target cells onto source cells
    wsrc = s.src.area.ravel() / s.src.area.sum()
    d = s.swe("test"); cases = {f"test{8 * i}": (d["X"][8 * i], np.array(d["F"][8 * i])) for i in range(a.nround)}
    for nm in an.STATES:
        X, U, Ft = analytic_case(s, nm); cases[nm] = (X, Ft)
    r = {"cycles": cyc}
    for nm, (x0, Ft) in cases.items():
        r[nm] = {}
        for m, F in fwd.items():
            x = x0.copy(); rows = []; t0 = time.time()
            h0, sd0, mass0 = x0[0], np.sqrt(np.sum(wsrc * (x0[0] - np.sum(wsrc * x0[0])) ** 2)), np.sum(wsrc * x0[0])
            for n in range(1, N + 1):
                y = F(x)
                if n in cyc:
                    e = el.rel(s.fluxes(y)["shf"], Ft[0], s.w)
                    rows.append({"n": n, "shf_err": e, "h_drift": float(np.sqrt(np.sum(wsrc * (x[0] - h0) ** 2)) / sd0),
                                 "mass_rel": float(np.sum(wsrc * x[0]) / mass0 - 1),
                                 "hmax_rel": float((x[0].max() - h0.max()) / sd0), "hmin_rel": float((x[0].min() - h0.min()) / sd0)})
                x = back(y)
            r[nm][m] = rows
            q = rows[-1]
            print(f"  roundtrip {nm} {m}: after {N} cycles h drift {q['h_drift']:.3e} mass {q['mass_rel']:+.1e} "
                  f"shf err {rows[0]['shf_err']:.4f} -> {q['shf_err']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return r


rs.STATS = rs.train_stats()
for tag in a.tags:
    t0 = time.time(); s, meta = load(tag)
    out = os.path.join(OUT, f"{tag}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    res["meta"] = {"tag": tag, "level": meta["level"], "seed": meta["seed"], "train_splits": meta.get("train_splits", "train"),
                   "device": str(s.dev), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(tag, flush=True)
    for w in a.what:
        res[w] = {"scale": scale, "sweep": sweep, "roundtrip": roundtrip}[w](s)
        json.dump(res, open(out, "w"), indent=1)
    print(f"{tag} done in {time.time() - t0:.0f}s -> {out}", flush=True)
