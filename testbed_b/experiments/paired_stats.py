"""Paired per snapshot comparison of SFNO+P against FV2+P, with a bootstrap over runs (8 snapshots per run)."""
import json, sys, numpy as np, torch
sys.argv = [sys.argv[0], "40", "32"]
CODE = open("spatial_exp.py").read()
pre = CODE.split("t0 = time.time()")[0]                       # grids, operators, helpers
exec(pre)
data = {s: prepare(f"data/{s}.npy") for s in ["train", "test", "ood"]}
mod = CODE[CODE.index("Xtr, Utr, _ = data"):CODE.index("results = {")]
exec(mod)
models = torch.load("sfno_models_e40.pt")
model = make_model(); model.load_state_dict(models["SFNO+P"]); model.eval()
rng = np.random.default_rng(0)
out = {}
for split in ["test", "ood"]:
    X, U, Ft = data[split]
    d = []
    for i in range(len(X)):
        z = classical(X[i], "FV2")
        fp = np.stack([T.project(z[k], X[i][k]) for k in range(3)])
        with torch.no_grad():
            sp = forward(z[None], X[i][None], True)[0].numpy()
        d.append([evaluate(fp, X[i], U[i], Ft[i])["shf"], evaluate(sp, X[i], U[i], Ft[i])["shf"]])
    d = np.array(d); rel = 1 - d[:, 1] / d[:, 0]
    runs = rel.reshape(-1, 8)                                  # 8 snapshots per run
    boots = [runs[rng.integers(0, len(runs), len(runs))].mean() for _ in range(5000)]
    out[split] = {"mean_rel_reduction": float(rel.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                  "win_fraction": float((d[:, 1] < d[:, 0]).mean()), "n_snapshots": int(len(d)), "n_runs": int(len(runs))}
    print(split, out[split])
json.dump(out, open("results_paired.json", "w"), indent=1)
