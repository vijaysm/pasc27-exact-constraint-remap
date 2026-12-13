"""Build the truth caches (data/swe_<kind>_L<k>_<split>[_cart][_tg<n>].npz) in parallel, one process per
(kind, level), so that training jobs on GPUs do not build them (stage 0: building the Cartesian level 0 caches
inside the GPU jobs took 16 min of setup and 5 min of evaluation per run).
Usage (from experiments/): python ../hpc/build_caches.py --vel cart --levels 0 1 2 [--splits train test ood ...]
"""
import argparse, os, sys, time
from multiprocessing import Pool

p = argparse.ArgumentParser()
p.add_argument("--vel", nargs="+", default=["cart"]); p.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
p.add_argument("--kinds", nargs="+", default=["structured", "unstructured"])
p.add_argument("--splits", nargs="+", default=["train", "test", "ood"]); p.add_argument("--procs", type=int, default=0)
a = p.parse_args()


def build(job):
    kind, lev, vel = job
    os.environ["OMP_NUM_THREADS"] = "4"
    sys.path.insert(0, os.getcwd())
    from learned import Setup
    t0 = time.time(); s = Setup(kind, "gnn", lev, vel=vel)
    for sp in a.splits:
        if os.path.exists(f"data/{sp}.npy"):
            s.swe(sp)
    return f"{kind} L{lev} {vel}: {a.splits} cached in {time.time() - t0:.0f}s"


jobs = [(k, l, v) for l in a.levels for k in a.kinds for v in a.vel]
jobs.sort(key=lambda j: -j[1])                                     # largest levels first
with Pool(a.procs or len(jobs)) as pool:
    for msg in pool.imap_unordered(build, jobs):
        print(msg, flush=True)
