"""Run independent held-out-development jobs and persist each log and exit status."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime,timezone
import subprocess,sys,os,json,time,argparse,itertools,fcntl,tempfile
here=Path(__file__).resolve().parents[1]
project=here.parents[1]; archive=project/'experiments/accuracy_upgrade'; seeds=(260730,20260731,314159)
def now(): return datetime.now(timezone.utc).isoformat()
def save(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)
def run(job):
    variant,fold,seed=job
    name=f'{variant}_fold{fold}_seed{seed}'; log=here/'logs'/f'{name}.log'; status=here/'logs'/f'{name}.status.json'
    with (here/'logs'/f'{name}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if status.exists() and json.loads(status.read_text()).get('exit_code')==0:return 0
        if variant=='unseen':
            entry=['unseen/train.py']; extra=[]; dest=variant
        elif variant in {'scale_only','drift_only'}:
            entry=['components/run_components.py','train'];extra=['--variant',variant];dest='components'
        elif variant=='cnn':
            entry=['cnn/fair_cnn.py','train'];extra=[];dest='cnn'
        locations=['--repo',str(project),'--work',str(here/'results'/dest)] if variant=='cnn' else ['--archive',str(archive),'--output',str(here/'results'/dest)]
        args=[sys.executable,*entry,*locations,'--fold',str(fold),'--seed',str(seed),'--device','cuda',*extra]
        state={'variant':variant,'fold':fold,'seed':seed,'command':args,'started_utc':now()};save(status,state)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1');tic=time.monotonic()
        with log.open('a') as out:
            out.write('\n'+now()+' START\n');out.flush(); proc=subprocess.run(args,cwd=here,env=env,stdout=out,stderr=subprocess.STDOUT)
        state.update(exit_code=proc.returncode,finished_utc=now(),seconds=round(time.monotonic()-tic,3));save(status,state)
        print(now(),name,proc.returncode,flush=True);return proc.returncode
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variants',nargs='+',required=True);p.add_argument('--jobs',type=int,default=3);p.add_argument('--stop-on-error',action='store_true');p.add_argument('--folds',type=int,choices=range(5),nargs='+',default=range(5));args=p.parse_args()
    jobs=list(itertools.product(args.variants,args.folds,seeds));(here/'logs').mkdir(exist_ok=True)
    failed=0
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks=[pool.submit(run,j) for j in jobs]
        for task in as_completed(tasks):
            if task.cancelled():continue
            if task.result()!=0:
                failed+=1
                if args.stop_on_error:
                    for t in tasks:t.cancel()
    sys.exit(int(bool(failed)))
