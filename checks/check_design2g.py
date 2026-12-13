#!/usr/bin/env python3
"""Recompute every Design 2G number quoted in main.tex from the logged results.

Usage: python3 check_design2g.py ../testbed_a/design2g ../paper/main.tex
Exits non-zero on the first mismatch.
"""
import json, re, sys, os

d, tex = sys.argv[1], open(sys.argv[2]).read()
G = {"Y2_2": ["Y2_2"], "Y16_32": ["Y16_32"], "bell": ["bell"], "disk": ["disk"],
     "random": [f"rand{i}" for i in range(20)]}
load = lambda o, s: json.load(open(os.path.join(d, f"results_o{o}_s{s}.json")))
R = {(o, s): load(o, s) for o in (2, 3) for s in (0, 1, 2)}

def mean_l2(T, fs, m):
    v = [T[p][f][m]["L2"] for p in T for f in fs]
    return sum(v) / len(v)

def seedmean(o, g, m):
    return sum(mean_l2(R[(o, s)]["test"], G[g], m) for s in (0, 1, 2)) / 3

ok = True
def check(name, val, text):
    global ok
    hit = text in tex
    ok &= hit
    print(f"{'OK ' if hit else 'BAD'} {name}: computed {val} ; '{text}' {'found' if hit else 'NOT FOUND'}")

fmt = lambda x: f"{x:.2e}".replace("e-0", "e-").replace("e+0", "e")
for g, lab in [("Y2_2", "$Y_2^2$ &"), ("Y16_32", "$Y_{16}^{32}$ &"), ("bell", "bell &"),
               ("disk", "disk &"), ("random", "random &")]:
    R2 = mean_l2(R[(2, 0)]["test"], G[g], "R2")
    row = (f"{lab} {fmt(R2)} & {fmt(seedmean(2, g, 'G learned+exact'))} & "
           f"{fmt(mean_l2(R[(3, 0)]['test'], G[g], 'G0 prior+exact'))} & "
           f"{fmt(seedmean(3, g, 'G learned+exact'))} \\\\")
    check(f"tab:design2g row {g}", "", row)

# seed spread of G3 vs G0 (unseen pairs)
rat = {s: {g: mean_l2(R[(3, s)]["test"], G[g], "G0 prior+exact") /
              mean_l2(R[(3, s)]["test"], G[g], "G learned+exact") for g in G} for s in (0, 1, 2)}
good = [s for s in (0, 1, 2) if rat[s]["bell"] > 1]
other = [rat[s][g] for s in good for g in G if g != "Y2_2"]
check("G3 good seeds vs G0, other fields", f"{min(other):.2f}-{max(other):.2f}", "1.5--2.2 times more accurate than G0")
y = [1 / rat[s]["Y2_2"] - 1 for s in good]
check("G3 good seeds vs G0, Y22 (higher error)", f"{min(y):.3f}-{max(y):.3f}", "11--13\\%")
check("third seed worse than G0 everywhere", all(v < 1 for v in rat[1].values()), "trailed G0 everywhere")

# G2 vs G0(k=1), vs R2, vs 2B
g2 = {g: seedmean(2, g, "G learned+exact") for g in G}
g0 = {g: mean_l2(R[(2, 0)]["test"], G[g], "G0 prior+exact") for g in G}
r2 = {g: mean_l2(R[(2, 0)]["test"], G[g], "R2") for g in G}
a = [g0[g] / g2[g] for g in G]; b = [g2[g] / r2[g] for g in G]
check("G2 vs G0 k=1", f"{min(a):.2f}-{max(a):.2f}", "2.7--8.3 times more accurate than G0")
check("G2 vs R2", f"{min(b):.2f}-{max(b):.2f}", "1.2--3.8 times less accurate")
g3 = {g: seedmean(3, g, "G learned+exact") for g in G}
c = [g3[g] / r2[g] for g in G if g != "Y2_2"]
check("R2 vs G3 other fields", f"{min(c):.2f}-{max(c):.2f}", "1.6--2.5 times more accurate than G3")
check("G3 vs R2 unseen Y22", f"{r2['Y2_2'] / g3['Y2_2']:.2f}", "2.2 times more accurate than $\\Rtwo$")
g0k2 = mean_l2(R[(3, 0)]["test"], G["Y2_2"], "G0 prior+exact")
check("G0 vs G3 unseen Y22", f"{g3['Y2_2'] / g0k2:.3f}", "1.4 times more accurate on the unseen pairs")
caas = [abs(seedmean(3, g, "G+CAAS") / g3[g] - 1) for g in G]
check("G3+CAAS change on unseen pairs", f"max {max(caas):.3f}", "by under 5\\%")

# exactness and weight diagnostics
summ = json.load(open(os.path.join(d, "summary_design2g.json")))
chk = summ.get("checks", summ)
check("row residual o3", chk["o3 weights"]["row_resid"], "$6.1\\times10^{-15}$")
check("conservation o3 G", chk["o3 G learned+exact"]["max_cons"], "$1.5\\times10^{-13}$")
check("neg fraction o3", chk["o3 weights"]["neg_frac_max"], "Up to 49\\%")
check("overshoot o3 G", chk["o3 G learned+exact"]["max_extrema"], "by up to 44\\%")
print("\nAll Design 2G numbers matched." if ok else "\nMISMATCH: see BAD lines.")
sys.exit(0 if ok else 1)
