"""Accuracy gain in physical units and overhead relative to the atmosphere step (structured S1)."""
import json, sys, time, numpy as np, torch
sys.argv = [sys.argv[0], "40", "32"]
CODE = open("spatial_exp.py").read()
exec(CODE.split("t0 = time.time()")[0])
data = {s: prepare(f"data/{s}.npy") for s in ["train", "test"]}
exec(CODE[CODE.index("Xtr, Utr, _ = data"):CODE.index("results = {")])
models = torch.load("sfno_models_e40.pt")
model = make_model(); model.load_state_dict(models["SFNO+P"]); model.eval()
a = tgt.area / tgt.area.sum()
X, U, Ft = data["test"]
acc = {m: {"rms_shf_Wm2": [], "rms_tau_mPa": [], "speed_bias": []} for m in ["FV2", "FV2+P", "SFNO+P", "oracle"]}
fine_speed = []
D = np.load("data/test.npy")
for i in range(len(X)):
    z = classical(X[i], "FV2")
    outs = {"FV2": z, "FV2+P": np.stack([T.project(z[k], X[i][k]) for k in range(3)]), "oracle": U[i]}
    with torch.no_grad():
        outs["SFNO+P"] = forward(z[None], X[i][None], True)[0].numpy()
    true_speed = F2T.W(np.sqrt(D[i, 1] ** 2 + D[i, 2] ** 2 + 1.0))
    for m, Y in outs.items():
        shf, tau = fluxes(Y[0], Y[1], Y[2], tgt.mu_c)
        acc[m]["rms_shf_Wm2"].append(np.sqrt(np.sum(a * (shf - Ft[i][0]) ** 2)))
        acc[m]["rms_tau_mPa"].append(1e3 * np.sqrt(np.sum(a * (tau - Ft[i][1]) ** 2)))
        acc[m]["speed_bias"].append(np.sum(a * (np.sqrt(Y[1] ** 2 + Y[2] ** 2 + 1.0) - true_speed)))
res = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in acc.items()}
res["flux_anomaly_std_Wm2"] = float(np.mean([np.sqrt(np.sum(a * (f[0] - np.sum(a * f[0])) ** 2)) for f in Ft]))
# atmosphere cost for one hour of model time at T85 (24 steps), same 2 cores
from torch_harmonics.examples import ShallowWaterSolver
s = ShallowWaterSolver(128, 256, 150.0, lmax=85, mmax=85, grid="equiangular").double()
u = s.random_initial_condition(mach=1.2); s.timestep(u, 24)
ts = []
for _ in range(3):
    t = time.perf_counter(); s.timestep(u, 24); ts.append(time.perf_counter() - t)
res["atm_hour_seconds"] = float(np.median(ts))
R = json.load(open("results_spatial_e40.json"))["timing"]
res["sfnop_event_seconds"] = R["SFNO+P_inference"]; res["fv1_event_seconds"] = R["FV1_sparse_spmv"]
res["overhead_fraction_1h_coupling"] = res["sfnop_event_seconds"] / res["atm_hour_seconds"]
json.dump(res, open("results_value.json", "w"), indent=1)
print(json.dumps(res, indent=1))
