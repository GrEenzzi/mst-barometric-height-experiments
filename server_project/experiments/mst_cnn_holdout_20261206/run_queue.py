"""Run independent fold/seed fits with the frozen, native-only checkpoint rule."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
WORK = ROOT / "work"
ARCHIVE = REPO / "experiments/mst_resub_20261125"
SEEDS = (260730, 20260731, 314159)
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
           CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
BASE = [sys.executable, str(ROOT / "holdout_train.py")]
ARGS = ["--repo", str(REPO), "--work", str(WORK),
        "--ppn-prep", str(ARCHIVE / "results/unseen/cache/dev")]

def run(log, argv):
    with (ROOT / "logs" / log).open("a", buffering=1) as f:
        print(json.dumps({"started": time.time(), "argv": argv}), file=f)
        subprocess.run(argv, check=True, env=ENV, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)

def train(job):
    fold, seed = job
    run(f"fold{fold}_seed{seed}.log", BASE + ["train", *ARGS, "--fold", str(fold), "--seed", str(seed)])
    print(f"Completed fold={fold} seed={seed}", flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run("prepare.log", BASE + ["prepare", *ARGS])
        jobs = [(fold,seed) for seed in SEEDS for fold in range(5)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            active = {pool.submit(train, j) for j in list(jobs)[:args.jobs]}
            pending = iter(jobs[args.jobs:])
            while active:
                done, active = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
                for result in done:
                    result.result()
                for _ in done:
                    j = next(pending, None)
                    if j is not None:
                        active.add(pool.submit(train,j))
        print("Finished all 15 training runs",flush=True)
if __name__ == "__main__":
    main()
