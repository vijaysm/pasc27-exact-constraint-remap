"""Run lines of a config file (train_gpu.py arguments) on the GPUs of one allocation, one process per GPU.

Partition is deterministic: allocation k of K takes lines i with i % K == k; inside the allocation, GPU g takes every
G-th of those. Runs whose runs/<tag>/eval.json exists are skipped; unfinished runs resume from their checkpoint
(train_gpu.py --resume), so the job can be resubmitted or requeued (#PBS -r y) after preemption or a walltime limit.
Usage (from experiments/): python ../hpc/ensemble.py CONFIG [--part k --nparts K] [--gpus G]
"""
import argparse, os, re, subprocess, sys, time
import torch

p = argparse.ArgumentParser()
p.add_argument("config"); p.add_argument("--part", type=int, default=0); p.add_argument("--nparts", type=int, default=1)
p.add_argument("--gpus", type=int, default=0, help="0 = all visible GPUs")
p.add_argument("--dry", action="store_true", help="print the plan (runs per GPU) and exit; works on a login node")
a = p.parse_args()
lines = [l.strip() for l in open(a.config) if l.strip() and not l.startswith("#")]
mine = [l for i, l in enumerate(lines) if i % a.nparts == a.part]
G = a.gpus or torch.cuda.device_count() or 1
tag = lambda l: re.search(r"--tag (\S+)", l).group(1)
todo = [l for l in mine if not os.path.exists(os.path.join("runs", tag(l), "eval.json"))]
print(f"part {a.part}/{a.nparts}: {len(mine)} runs, {len(todo)} to do, {G} GPUs", flush=True)
cpus = max(1, (os.cpu_count() or 8) // G)
if a.dry:
    for g in range(G):
        print(f"gpu {g}: " + " ".join(tag(l) for l in todo[g::G]))
    sys.exit(0)


def worker(g):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS=str(min(cpus, 8)))
    for l in todo[g::G]:
        os.makedirs("logs", exist_ok=True); t = tag(l)
        with open(f"logs/{t}.log", "a") as f:
            r = subprocess.run([sys.executable, "-W", "ignore", "train_gpu.py", *l.split(), "--resume"], env=env, stdout=f, stderr=subprocess.STDOUT)
        print(f"gpu {g} {t} exit {r.returncode} {time.strftime('%H:%M:%S')}", flush=True)


procs = []
for g in range(G):
    pid = os.fork()
    if pid == 0:
        worker(g); os._exit(0)
    procs.append(pid)
for pid in procs:
    os.waitpid(pid, 0)
