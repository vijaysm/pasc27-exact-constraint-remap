"""Write job array config files (one line of train_gpu.py arguments per run).

  stage1  scale up of the round 4 protocol on the same data: seeds, width, P vs P2 in the loop, 100 epochs
  stage2  diversified data, leave one family out (needs data/div_<family>_{train,test}.npy from gen_diverse.py)
  stage3  tests of the conclusions (hpc/prep_stage3.sh makes the data): SFNO velocity x epochs (2x2), rotation augmented
          training, held out families at levels 1 and 2, learning curve at level 2
All runs carry velocity as Cartesian components (--vel cart). Edit the lists below after stage 0 (bench_gpu.py) has measured the cost per epoch; the counts are printed.
Usage: python make_configs.py stage1 > configs_stage1.txt
"""
import sys

stage = sys.argv[1]
lines = []
if stage == "stage1":
    SEEDS = [0, 1, 2, 3, 4]
    for lev, combos in [(0, [("structured", "gnn"), ("unstructured", "gnn"), ("structured", "sfno"), ("unstructured", "sfno")]),
                        (1, [("structured", "gnn"), ("unstructured", "gnn")]),
                        (2, [("structured", "gnn"), ("unstructured", "gnn")])]:
        for kind, arch in combos:
            widths = {"gnn": [64, 128], "sfno": [32, 64]}[arch] if lev < 2 else {"gnn": [64], "sfno": [32]}[arch]
            for w in widths:
                for proj in (["P", "P2"] if lev < 2 else ["P2"]):
                    for sd in SEEDS:
                        bs, mic = (4, 4) if lev == 0 else (4, 1)
                        lines.append(f"--kind {kind} --arch {arch} --level {lev} --epochs 100 --batch {bs} --micro {mic} --vel cart "
                                     f"--width {w} --proj {proj} --seed {sd} --tag s1_{arch}_{kind}_L{lev}_w{w}_{proj}_cart_s{sd}")
elif stage == "stage2":
    FAM = ["slope", "rh", "geo", "galewsky"]
    for held in ["none"] + ["rh", "geo"]:
        tr = ["train"] + [f"div_{f}_train" for f in FAM if f != held]
        ev = ["test", "ood"] + [f"div_{f}_test" for f in FAM]
        for kind in ["structured", "unstructured"]:
            for sd in [0, 1, 2]:
                lines.append(f"--kind {kind} --arch gnn --level 0 --epochs 100 --batch 4 --width 64 --proj P2 --vel cart --seed {sd} "
                             f"--train-splits {','.join(tr)} --eval-splits {','.join(ev)} --tag s2_gnn_{kind}_L0_hold{held}_s{sd}")
elif stage == "stage3":
    # a) SFNO: velocity representation x training length, structured level 0, P (as S1); cart/100 epochs is S1 itself
    for vel in ["latlon", "cart"]:
        for ep in [40, 100]:
            if (vel, ep) == ("cart", 100):
                continue
            for sd in [0, 1, 2, 3, 4]:
                lines.append(f"--kind structured --arch sfno --level 0 --epochs {ep} --batch 4 --micro 4 --vel {vel} --width 32 --proj P "
                             f"--seed {sd} --tag s3_sfno_structured_L0_w32_P_{vel}_e{ep}_s{sd}")
    # b) rotation: same runs as train.npy, each rotated on the sphere (gen_extra.py rotate), same size as S1g
    for lev in [0, 1]:
        mic = 4 if lev == 0 else 1
        for sd in [0, 1, 2, 3, 4]:
            lines.append(f"--kind structured --arch gnn --level {lev} --epochs 100 --batch 4 --micro {mic} --vel cart --width 64 --proj P2 "
                         f"--seed {sd} --train-splits rot_train --tag s3_gnn_structured_L{lev}_rot_s{sd}")
    # c) held out families (stage 2 protocol) at levels 1 and 2, structured pair
    FAM = ["slope", "rh", "geo", "galewsky"]
    for lev in [1, 2]:
        for held in ["none", "rh", "geo"]:
            tr = ["train"] + [f"div_{f}_train" for f in FAM if f != held]
            ev = ["test", "ood"] + [f"div_{f}_test" for f in FAM]
            for sd in [0, 1, 2]:
                lines.append(f"--kind structured --arch gnn --level {lev} --epochs 100 --batch 4 --micro 1 --width 64 --proj P2 --vel cart "
                             f"--seed {sd} --train-splits {','.join(tr)} --eval-splits {','.join(ev)} --tag s3_gnn_structured_L{lev}_hold{held}_s{sd}")
    # d) learning curve at level 2: first 25% and 50% of the training runs (100% is S1g)
    for f in [25, 50]:
        for sd in [0, 1, 2]:
            lines.append(f"--kind structured --arch gnn --level 2 --epochs 100 --batch 4 --micro 1 --vel cart --width 64 --proj P2 "
                         f"--seed {sd} --train-splits train_f{f} --tag s3_gnn_structured_L2_f{f}_s{sd}")
    # longest first (ensemble.py deals lines round robin over nodes and GPUs): A100 hours measured in S1g/S1d, scaled by data size
    est = lambda l: (4 ** int(l.split("--level ")[1][0])) * (3.7 if "div_" in l else 1) * (0.25 if "_f25" in l else 0.5 if "_f50" in l else 1) \
        * (0.3 if "sfno" in l else 1)
    lines.sort(key=est, reverse=True)
print("\n".join(lines))
print(f"{stage}: {len(lines)} runs", file=sys.stderr)
