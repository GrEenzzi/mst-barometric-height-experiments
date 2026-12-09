"""Launch the fifteen predeclared held-rule training fits on the available GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,default=3)
    a=p.parse_args()
    if not 1<=a.jobs<=15: p.error("jobs must be between 1 and 15")
    here=Path(__file__).resolve().parent
    repo=here.parents[1]; work=here/"work"; logs=here/"logs"
    logs.mkdir(exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",CUBLAS_WORKSPACE_CONFIG=":4096:8",PYTHONUNBUFFERED="1")
    def run(item):
        f,s=item
        cmd=[sys.executable,"-u",str(here/"gru_train.py"),"--repo",str(repo),"--work",str(work),"--fold",str(f),"--seed",str(s)]
        with (logs/f"train_f{f}_s{s}.log").open("a") as stream:
            subprocess.run(cmd,cwd=here,stdout=stream,stderr=subprocess.STDOUT,env=env,check=True)
        print(f"Completed fold={f} seed={s}",flush=True)
    with (here/"queue.lock").open("a") as lock, ThreadPoolExecutor(max_workers=a.jobs) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        list(pool.map(run,[(f,s) for s in (260730,20260731,314159) for f in range(5)]))
    print("Finished all 15 training runs",flush=True)
