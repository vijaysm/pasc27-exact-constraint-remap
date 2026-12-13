"""Train and evaluate one constrained learned operator on a GPU (or CPU) with seeds, widths and P or P2 in the loop.

Same loss, optimizer and schedule as train_level.py (Adam 2e-3, cosine, area weighted MSE of normalized fields after
the projection). Data, operators and the model live on --device. Checkpoints every epoch and resumes automatically
(--resume) so that Slurm jobs can be requeued. Writes runs/<tag>/{model.pt, ckpt.pt, train.json, eval.json}.

Example:  python train_gpu.py --kind structured --arch gnn --level 0 --epochs 20 --batch 4 --seed 0 --device cuda
Reproduction of round 4 (CPU, bitwise for the forward pass): --device cpu --solver lu --seed 0 --width 64 --layers 6
"""
import argparse, json, os, platform, sys, time, numpy as np, torch
from learned import Setup

p = argparse.ArgumentParser()
p.add_argument("--kind", required=True, choices=["structured", "unstructured"])
p.add_argument("--arch", required=True, choices=["gnn", "sfno"])
p.add_argument("--level", type=int, default=0)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--micro", type=int, default=0, help="micro batch for gradient accumulation (0 = batch)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--width", type=int, default=None, help="GNN hidden width (64) or SFNO embed dim (32)")
p.add_argument("--layers", type=int, default=None, help="GNN message passing layers (6) or SFNO layers (4)")
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--proj", default="P", choices=["P", "P2"], help="projection inside the forward pass")
p.add_argument("--solver", default="auto", choices=["auto", "lu", "chol", "cg"])
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--threads", type=int, default=0)
p.add_argument("--tag", default=None)
p.add_argument("--resume", action="store_true")
p.add_argument("--no-analytic", action="store_true")
p.add_argument("--eval-only", action="store_true")
p.add_argument("--train-splits", default="train", help="comma separated data splits (data/<split>.npy), e.g. train,div_slope_train")
p.add_argument("--eval-splits", default="test,ood", help="comma separated splits for evaluation")
p.add_argument("--vel", default="latlon", choices=["latlon", "cart"], help="velocity representation (cart: Vx, Vy, Vz)")
a = p.parse_args()

if a.threads:
    torch.set_num_threads(a.threads)
tag = a.tag or f"{a.arch}_{a.kind}_L{a.level}_{a.proj}_w{a.width or 'd'}_s{a.seed}"
out = os.path.join("runs", tag); os.makedirs(out, exist_ok=True)
np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = torch.device(a.device); sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

t_setup = time.time()
s = Setup(a.kind, a.arch, a.level, device=a.device, solver=a.solver, proj=a.proj, width=a.width, layers=a.layers, vel=a.vel)
splits = a.train_splits.split(",")
model = s.build_model(seed=a.seed, train_splits=splits if len(splits) > 1 else splits[0])
tr = s.swe_cat(splits)
Xtr, Utr, Btr = s.T_(tr["X"]), s.T_(tr["U"]), s.T_(s.base_tr)
n = len(Xtr); bs = a.batch; micro = a.micro or bs
opt = torch.optim.Adam(model.parameters(), lr=a.lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
w = s.T_(s.w); sd = s.std_t
t_setup = time.time() - t_setup
meta = dict(vars(a), tag=tag, n_train=n, params=int(sum(q.numel() for q in model.parameters())), setup_seconds=round(t_setup, 1),
            solver_used=getattr(getattr(s, "tP", None), "solver", "separable"), torch=torch.__version__,
            python=platform.python_version(), host=platform.node(),
            gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None, argv=sys.argv,
            truth_grid_nlat=getattr(s, "truth_nl", None))

ep0, hist = 0, []
ck = os.path.join(out, "ckpt.pt")
if a.resume and os.path.exists(ck):
    c = torch.load(ck, map_location=dev, weights_only=False)
    model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
    ep0, hist = c["epoch"], c["hist"]; np.random.set_state(c["np_rng"]); torch.set_rng_state(c["torch_rng"])
    print(f"resumed at epoch {ep0}", flush=True)

if not a.eval_only:
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time() - sum(h["seconds"] for h in hist)
    for ep in range(ep0, a.epochs):
        model.train(); perm = np.random.permutation(n); tot = 0.0; te = time.time()
        for b in range(0, n, bs):
            idx = perm[b:b + bs]; opt.zero_grad(set_to_none=True)
            for c in range(0, len(idx), micro):
                j = torch.as_tensor(idx[c:c + micro], device=dev)
                Y = s.fwd(Btr[j], Xtr[j])
                loss = (w * ((Y - Utr[j]) / sd) ** 2).sum(-1).mean() * len(j) / len(idx)
                loss.backward(); tot += loss.item() * len(idx)
            opt.step()
        sched.step(); sync()
        hist.append({"epoch": ep + 1, "loss": tot / n, "seconds": round(time.time() - te, 2)})
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / n:.4e} {time.time() - t0:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1, "hist": hist,
                    "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}, ck)
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    meta.update(train_seconds=round(sum(h["seconds"] for h in hist), 1), hist=hist,
                peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None)
    json.dump(meta, open(os.path.join(out, "train.json"), "w"), indent=1)
else:
    model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location=dev))

# ------------------------------------------------------------------ evaluation
import analytic as an, refine_study as rs, eval_lib as el
rs.STATS = rs.train_stats()
sfuns = {} if a.no_analytic else {nm: rs.rescaled_state_fun(nm) for nm in an.STATES}
t1 = time.time(); rec = el.evaluate(s, splits=a.eval_splits.split(","), sfuns=sfuns); rec["eval_seconds"] = round(time.time() - t1, 1); rec["meta"] = meta
json.dump(rec, open(os.path.join(out, "eval.json"), "w"), indent=1)
g = rec["swe"][a.eval_splits.split(",")[0]]["shf"]
print(tag, "test shf FV2+P %.4f learned %.4f gain %.1f%% [%.1f, %.1f]" % (g["FV2+P"], g["learned"], 100 * g["paired"]["mean"],
      100 * g["paired"]["ci95"][0], 100 * g["paired"]["ci95"][1]),
      " ".join(f"{k} shf learned/FV2+P2 {v['learned']['shf'] / v['FV2+P2']['shf']:.2f}" for k, v in rec["analytic"].items()), flush=True)
