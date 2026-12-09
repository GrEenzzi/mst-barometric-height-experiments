"""Run the frozen evaluations as each training family finishes; resumable on re-entry."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,fcntl,itertools,json,os,subprocess,sys,time
root=Path(__file__).resolve().parents[1];project=root.parents[1];archive=project/'experiments/accuracy_upgrade'
def now():return datetime.now(timezone.utc).isoformat()
def run_stage(name,command):
    state=root/'logs'/f'eval_{name}.json';log=state.with_suffix('.log')
    with state.with_suffix('.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if state.exists() and json.loads(state.read_text()).get('exit_code')==0:return
        info={'started_utc':now(),'command':command};state.write_text(json.dumps(info,indent=2))
        with log.open('a') as out:
            out.write(now()+' START\n');out.flush();result=subprocess.run([sys.executable,*command],cwd=root,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8'))
        info.update(exit_code=result.returncode,finished_utc=now());state.write_text(json.dumps(info,indent=2))
        if result.returncode:raise RuntimeError(str(log))
def wait_jobs(variants):
    names=[root/'logs'/f'{v}_fold{f}_seed{s}.status.json' for v,f,s in itertools.product(variants,range(5),(260730,20260731,314159))];
    while True:
        codes=[json.loads(p.read_text()).get('exit_code') if p.exists() else None for p in names]
        if any(c is not None and c!=0 for c in codes):raise RuntimeError('A training task exited nonzero in '+str(variants))
        if all(c==0 for c in codes):return
        time.sleep(10)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family',choices=['unseen','components','cnn']);a=p.parse_args().family
    variants={'unseen':['unseen'],'components':['scale_only','drift_only'],'cnn':['cnn']}[a];wait_jobs(variants)
    dest=str(root/'results'/a); opts=['--archive',str(archive),'--output',dest]
    if a=='components':
        with ThreadPoolExecutor(2) as t:
            futures=[t.submit(run_stage,f'components_fold{i}',['components/run_components.py','evaluate',*opts,'--fold',str(i),'--device','cpu']) for i in range(5)]
            for f in as_completed(futures):f.result()
        run_stage('components',['components/run_components.py','summarize',*opts]);
    elif a=='unseen':run_stage('unseen',['unseen/evaluate.py',*opts,'--device','cpu'])
    else:run_stage('cnn',['cnn/fair_cnn.py','evaluate','--repo',str(project),'--work',dest,'--device','cuda'])
