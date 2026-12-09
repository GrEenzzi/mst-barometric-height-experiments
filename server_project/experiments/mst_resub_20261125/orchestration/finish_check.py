from pathlib import Path
import json,subprocess,sys,time
root=Path(__file__).resolve().parents[1]
files=[root/'logs'/f'eval_{g}.json' for g in ['cnn','components','unseen']]
while True:
    codes=[json.loads(p.read_text()).get('exit_code') if p.exists() else None for p in files]
    if any(c not in (None,0) for c in codes):raise RuntimeError(f'Evaluation failure {codes}')
    if codes==[0,0,0]:break
    time.sleep(5)
subprocess.run([sys.executable,str(root/'orchestration/audit_finished.py')],cwd=root,check=True)
