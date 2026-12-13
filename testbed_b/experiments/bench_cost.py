"""Same hardware cost of one coupled model hour, per component, for the matched cost comparison (prop:cost, tab:matched).

Times, at refinement levels 0 to 3 on one node, with every number from the same machine and software stack:
  atm        one model hour of the torch-harmonics shallow water atmosphere at the source resolution of the level
             (as refine_study.atmcost: nlat = 32 2^k, dt = 150 s * 128 / nlat, double precision), on --device
  fv2        FV2 of the C = 4 carried channels (h, Vx, Vy, Vz) for one transfer; numpy and scipy, always on the CPU
  P2         the second order projection of one transfer (tproj.SparseProjector, solver 'auto'), on --device
  learned    one transfer of the learned operator as deployed: FV2 (CPU), host to device copy, network, P2 (device),
             for the graph network (width 64, 6 layers) and the SFNO (width 32, 4 layers), weights untrained
             (inference cost does not depend on the weight values)
With --batch B, each transfer moves B states at once (records are per transfer of all B; output name gets _b<B>).
Per transfer times are medians over --reps repetitions after one warm up; GPU work is synchronized before each clock.
No training data are needed: the normalisation statistics come from two random samples.
Unstructured levels need data/umesh.pkl (level 0) and data/umesh_L<k>.pkl (python refine_study.py build).

Usage (one node; see hpc/bench_cost_polaris.pbs):
  python bench_cost.py --device cuda --levels 0 1 2 3
  python bench_cost.py --device cpu --threads 32 --levels 0 1 2 3
Writes results/bench_cost/<host>_<device>_t<threads>.json (merged over calls), one record per (kind, level).
"""
import argparse, json, os, platform, time, numpy as np, torch

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--threads", type=int, default=0, help="torch and BLAS threads on the CPU (0: leave as is)")
p.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2, 3])
p.add_argument("--kinds", nargs="+", default=["structured", "unstructured"])
p.add_argument("--archs", nargs="+", default=["gnn", "sfno"])
p.add_argument("--reps", type=int, default=10)
p.add_argument("--solver", default="auto", help="P2 solver: auto (lu on CPU; chol up to 40000 source cells, else cg, on GPU), lu, chol, cg")
p.add_argument("--batch", type=int, default=1, help="states per transfer (B states of C channels moved together, as a coupler moves many fields); "
               "FV2 loops over them on the CPU, the network and P2 take the batch at once")
p.add_argument("--atm-hours", type=float, default=1.0, help="model hours timed for the atmosphere (scaled to 1 h)")
p.add_argument("--skip-atm", action="store_true")
p.add_argument("--suffix", default="", help="appended to the output name (e.g. _rep for repeats; the table scripts read only <host>_<dev>_t<n>.json)")
p.add_argument("--out", default=None)
a = p.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.threads)
from learned import Setup  # noqa: E402  (after the thread settings)

dev = torch.device(a.device)
sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = a.out or os.path.join(ROOT, "results", "bench_cost", f"{platform.node()}_{dev.type}_t{torch.get_num_threads()}" + ("" if a.solver == "auto" else f"_{a.solver}")
                        + ("" if a.batch == 1 else f"_b{a.batch}") + a.suffix + ".json")
os.makedirs(os.path.dirname(out), exist_ok=True)
res = json.load(open(out)) if os.path.exists(out) else {}
res["_meta"] = {"host": platform.node(), "device": str(dev), "threads": torch.get_num_threads(), "cpus": os.cpu_count(),
                "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "torch": torch.__version__,
                "numpy": np.__version__, "batch": a.batch, "solver_arg": a.solver, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "reps": a.reps}


def timed(fn, reps):
    fn(); sync(); ts = []
    for _ in range(reps):
        sync(); t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), float(np.min(ts)), float(np.max(ts))


def atm_cost(k):
    from torch_harmonics.examples import ShallowWaterSolver
    nlat = 32 * 2 ** k; dt = 150.0 * 128 / nlat; steps = max(1, int(round(a.atm_hours * 3600 / dt)))
    s = ShallowWaterSolver(nlat, 2 * nlat, dt, lmax=int(nlat * 2 / 3), mmax=int(nlat * 2 / 3), grid="equiangular").double().to(dev)
    u = s.random_initial_condition(mach=1.0); s.timestep(u, 2); sync()
    reps = 3 if nlat <= 128 else 1
    ts = []
    for _ in range(reps):
        sync(); t = time.perf_counter(); s.timestep(u, steps); sync(); ts.append((time.perf_counter() - t) / a.atm_hours)
    return {"nlat": nlat, "dt": dt, "steps_timed": steps, "seconds_per_hour": float(np.median(ts))}


def fake_data(S, n=2, seed=0):  # n >= 2 for the statistics
    """Two random samples in place of the training set, only for the normalisation statistics of build_model."""
    g = np.random.default_rng(seed)
    X = g.standard_normal((n, S.C, S.m)); X[:, 0] += 1e4
    U = g.standard_normal((n, S.C, S.n)); U[:, 0] += 1e4
    return {"X": X, "U": U}


for k in a.levels:
    for kind in a.kinds:
        key = f"{kind}_L{k}"
        rec = res.get(key, {})
        try:
            S = Setup(kind, a.archs[0], k, device=a.device, solver=a.solver, proj="P2", vel="cart")
        except FileNotFoundError as e:
            print(f"skip {key}: {e}", flush=True); continue
        rec.update({"n_src": int(S.m), "n_tgt": int(S.n), "channels": S.C})
        xb = fake_data(S, n=max(2, a.batch))["X"][:a.batch]; x = xb[0]
        fv2b = lambda: np.stack([S.fv2(xi) for xi in xb])
        rec["fv2"] = timed(fv2b, a.reps)
        baseb = fv2b(); base = baseb[0]; Zt, Xt = S.T_(baseb), S.T_(xb)
        rec["P2"] = timed(lambda: S.proj_t(Zt, Xt), a.reps)
        rec["P2_solver"] = S.tP.solver
        tP = S.tP
        for arch in a.archs:
            try:
                L = Setup(kind, arch, k, device=a.device, solver=a.solver, proj="P2", vel="cart")
                L.tP = tP; L.proj_t = tP.apply                       # reuse the factorization built above
                L.swe_cat = lambda splits, L=L: fake_data(L)
                L.build_model(seed=0); L.model.eval()
                nparam = sum(q.numel() for q in L.model.parameters())

                def transfer(L=L):
                    with torch.no_grad():
                        b = np.stack([L.fv2(xi) for xi in xb])       # CPU, as in train_gpu.py
                        return L.fwd(b, xb)

                def network_only(L=L, b=baseb):
                    with torch.no_grad():
                        return L.fwd(b, xb, constrained=False)
                rec[f"learned_{arch}"] = timed(transfer, a.reps)
                rec[f"network_{arch}"] = timed(network_only, a.reps)
                rec[f"params_{arch}"] = int(nparam)
                if dev.type == "cuda":
                    rec[f"peak_mem_gb_{arch}"] = torch.cuda.max_memory_allocated() / 2 ** 30
                    torch.cuda.reset_peak_memory_stats()
                del L
            except (RuntimeError, MemoryError) as e:                 # e.g. out of memory at level 3
                rec[f"learned_{arch}"] = f"failed: {str(e)[:200]}"
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        if kind == "structured" and not a.skip_atm:
            rec["atm"] = atm_cost(k)
        res[key] = rec
        json.dump(res, open(out, "w"), indent=1)
        summ = {q: (round(1e3 * v[0], 2) if isinstance(v, (list, tuple)) else v) for q, v in rec.items()
                if q.startswith(("fv2", "P2", "learned", "network"))}
        print(key, rec["n_src"], "->", rec["n_tgt"], "ms:", summ, "atm s/h:", rec.get("atm", {}).get("seconds_per_hour"), flush=True)
        del S
print("wrote", out)
