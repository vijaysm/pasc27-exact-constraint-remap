"""Figures of the zero-shot tests: one learned operator across cell types, and the ocean target with land holes
(levels 0 to 3, level 3 from the Perlmutter runs). Usage: python3 make_figures.py ../zeroshot figures"""
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

exp, figdir = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "legend.fontsize": 7, "legend.frameon": False})
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3"]
SMOOTH = ["Y22", "hills", "TC2_h", "RH4_h", "vortex"]
gm = lambda v: float(np.exp(np.mean(np.log(v))))

# ---------------- one operator across cell types: geometric mean over smooth fields of error / FV2
PAIRS = [("cs64-ll180", "CS→LL"), ("cs64-vor6", "CS→Vor"), ("ll90-cs64", "LL→CS"), ("ll90-vor6", "LL→Vor")]
def topo(tag):
    f = f"{exp}/results_topology_{tag}_candv3.json"
    base = json.load(open(f"{exp}/results_topology_{tag}.json"))
    d2 = json.load(open(f)) if os.path.exists(f) else base
    agg = json.load(open(f"{exp}/results_topology_{tag}_agg.json"))
    return base, d2, agg
methods = [("FV1", "FV1"), ("CAAS ext.", "FV2u+CAAS extended"), ("FV2+P2 merged", "agg"), ("D1", "D1 learned limiter s{}"),
           ("2B", "2B s{}"), ("2C+CAAS", "2C+CAAS s{}")]
vals = {m: [] for m, _ in methods}
for tag, _ in PAIRS:
    base, d2, agg = topo(tag)
    fv2 = np.array([base["fields"][f]["FV2"]["l2"] for f in SMOOTH])
    for m, key in methods:
        if key == "agg":
            v = np.array([agg["fields"][f]["FV2+P2 agg1.0"]["l2"] for f in SMOOTH]); vals[m].append((gm(v / fv2), None, None)); continue
        if "{}" not in key:
            v = np.array([base["fields"][f][key]["l2"] for f in SMOOTH]); vals[m].append((gm(v / fv2), None, None)); continue
        src = base if m == "D1" else d2
        per = [gm(np.array([src["fields"][f][key.format(s)]["l2"] for f in SMOOTH]) / fv2) for s in range(5)]
        vals[m].append((np.mean(per), min(per), max(per)))
fig, ax = plt.subplots(figsize=(3.4, 2.0))
w = 0.8 / len(methods); x = np.arange(len(PAIRS))
for k, (m, _) in enumerate(methods):
    xx = x + (k - (len(methods) - 1) / 2) * w
    mv = np.array([v[0] for v in vals[m]])
    ax.bar(xx, mv, w, color=COLORS[k], label=m, linewidth=0)
    if vals[m][0][1] is not None:
        lo = np.array([v[1] for v in vals[m]]); hi = np.array([v[2] for v in vals[m]])
        ax.errorbar(xx, mv, yerr=[mv - lo, hi - mv], fmt="none", ecolor="k", elinewidth=0.6, capsize=1.2)
ax.set_yscale("log"); ax.axhline(1.0, color="k", lw=0.6, ls="--")
ax.set_xticks(x, [p[1] for p in PAIRS]); ax.set_ylabel("error / error(FV2)")
fig.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.55, 1.0), handlelength=1.2, columnspacing=0.8)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.8))
fig.savefig(f"{figdir}/fig_crossmesh.pdf")

# ---------------- ocean target with land holes: Y22 error against level, global and in coastal cells
lev = [0, 1, 2, 3]
R = [json.load(open(f"{exp}/results_masked_globe_L{k}.json" if k < 3 else f"{exp}/perlmutter/batch1/results_masked_globe_L3.json")) for k in lev]
series = [("FV2", "FV2"), (r"FV2+$P_2$, all cells", "FV2+P2 (masked)"),
          (r"FV2+$P_2$, $f_j\geq 1/2$", "FV2+P2 (masked, f>=0.5)")]
fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
for ax, key, title in ((axs[0], "l2", "all ocean cells"), (axs[1], "l2_coast", "coastal cells")):
    for k_, (lab, m) in enumerate(series):
        y = [r["fields"]["Y22"][m][key] if m in r["fields"]["Y22"] else np.nan for r in R]
        sty = dict(marker="o", ms=3, lw=1.0, ls="-")
        if "all cells" in lab: sty.update(ls="--")
        if lab == "FV2": sty.update(lw=3.0, alpha=0.45, marker=None)
        if "f>=" in m: sty.update(marker="x", ms=4)
        ax.plot(lev, y, color=COLORS[k_], label=lab, **sty)
    ax.set_yscale("log"); ax.set_xticks(lev, [rf"$\Omega_{k}$" for k in lev]); ax.set_title(title, fontsize=8)
    ax.set_ylim(1e-5, 6e-1)
axs[0].set_ylabel(r"relative $L_2$ error, $Y_2^2$")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1.3, columnspacing=0.7)
fig.set_size_inches(3.4, 1.8)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.85))
fig.savefig(f"{figdir}/fig_masked.pdf")

# ---------------- round trip on the Testbed B pair (CS ne16 <-> Voronoi level 5)
rt = json.load(open(f"{exp}/results_roundtrip_his.json"))
L = np.arange(1, rt["lmax"] + 1)
fig, ax = plt.subplots(figsize=(3.4, 2.0))
for k_, (lab, key) in enumerate([("FV1", "FV1"), ("FV2 unlimited", "FV2u"), ("FV2+P2 there, FV1 back", "FV2u+P2|FV1")]):
    ax.plot(L, rt["gain1"][key], color=COLORS[k_], lw=1.0, label=lab)
for k_, (lab, pref) in enumerate([("2A", "A_s"), ("2B", "B_s"), ("2C", "C_s")]):
    G = np.array([rt["gain1"][f"{pref}{s}"] for s in range(5)])
    ax.fill_between(L, G.min(0), G.max(0), color=COLORS[3 + k_], alpha=0.35, lw=0)
    ax.plot(L, G.mean(0), color=COLORS[3 + k_], lw=1.0, label=lab)
ax.set_xlabel(r"spherical harmonic degree $\ell$"); ax.set_ylabel("gain of one round trip")
ax.set_ylim(0, 1.02)
ax.legend(ncol=2, loc="lower left", handlelength=1.4)
fig.tight_layout(pad=0.3)
fig.savefig(f"{figdir}/fig_spectrum_his.pdf")
print("written")
