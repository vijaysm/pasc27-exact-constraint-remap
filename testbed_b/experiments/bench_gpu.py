"""Measure training step time and peak memory of each configuration, to size the GPU budget before long runs.

For every (kind, arch, level, width, proj) given, builds the setup (this also builds the data caches for the level),
runs a few warm up steps and then times N optimizer steps at the given batch size.
Usage: python bench_gpu.py --levels 0 1 2 --widths 64 128 --projs P P2 --steps 10 [--device cuda]
Writes bench_<host>.json (appends).
"""
import argparse, json, os, platform, time, numpy as np, torch
from learned import Setup

p = argparse.ArgumentParser()
p.add_argument("--kinds", nargs="+", default=["structured", "unstructured"])
p.add_argument("--archs", nargs="+", default=["gnn", "sfno"])
p.add_argument("--levels", nargs="+", type=int, default=[0, 1])
p.add_argument("--widths", nargs="+", type=int, default=[0], help="0 = default width")
p.add_argument("--projs", nargs="+", default=["P"])
p.add_argument("--batch", type=int, default=4)
p.add_argument("--steps", type=int, default=10)
p.add_argument("--solver", default="auto")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()
dev = torch.device(a.device); sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
fn = f"bench_{platform.node()}.json"; res = json.load(open(fn)) if os.path.exists(fn) else {}
for lev in a.levels:
    for kind in a.kinds:
        for arch in a.archs:
            for wd in a.widths:
                for proj in a.projs:
                    key = f"{arch}_{kind}_L{lev}_w{wd or 'd'}_{proj}_b{a.batch}"
                    try:
                        t0 = time.time()
                        s = Setup(kind, arch, lev, device=a.device, solver=a.solver, proj=proj, width=wd or None)
                        model = s.build_model(); tr = s.swe("train"); setup_s = time.time() - t0
                        X, U, B = s.T_(tr["X"]), s.T_(tr["U"]), s.T_(s.base_tr)
                        opt = torch.optim.Adam(model.parameters(), lr=2e-3); w = s.T_(s.w)
                        if dev.type == "cuda":
                            torch.cuda.reset_peak_memory_stats()
                        ts = []
                        for it in range(a.steps + 2):
                            j = torch.as_tensor(np.random.choice(len(X), a.batch, replace=False), device=dev)
                            sync(); t = time.perf_counter()
                            opt.zero_grad(); Y = s.fwd(B[j], X[j])
                            loss = (w * ((Y - U[j]) / s.std_t) ** 2).sum(-1).mean(); loss.backward(); opt.step()
                            sync(); ts.append(time.perf_counter() - t)
                        st = float(np.median(ts[2:])); n = len(X)
                        r = {"setup_s": round(setup_s, 1), "step_s": st, "epoch_s_est": st * (n // a.batch),
                             "solver": getattr(getattr(s, "tP", None), "solver", "separable"), "n_src": s.m, "n_tgt": s.n,
                             "params": int(sum(q.numel() for q in model.parameters())),
                             "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None,
                             "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "torch": torch.__version__}
                    except Exception as e:                       # record out of memory and other failures, continue
                        r = {"error": repr(e)[:300]}
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                    res[key] = r; print(key, r, flush=True)
                    json.dump(res, open(fn, "w"), indent=1)
