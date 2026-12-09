from pathlib import Path
from collections import Counter
from statistics import median
from datetime import datetime,timezone
import json
root=Path(__file__).resolve().parents[1];results=root/'results'; logs=root/'logs'; now=datetime.now(timezone.utc)
print(now.astimezone().isoformat(timespec='seconds'))
for v in ('unseen','scale_only','drift_only','cnn'):
    states=[json.loads(p.read_text()) for p in logs.glob(v+'_*.status.json')];done=[s for s in states if s.get('exit_code')==0]; active=[s for s in states if 'exit_code' not in s];bad=[s for s in states if s.get('exit_code',0)!=0]; durations=[s['seconds'] for s in done]
    print(v, 'done',len(done), 'active',len(active), 'failed',len(bad),'median_s',round(median(durations)) if durations else '-', 'range_s', [round(min(durations)),round(max(durations))] if durations else '-', 'active_elapsed_s',[round((now-datetime.fromisoformat(s['started_utc'])).total_seconds()) for s in active]);
    for s in bad:print('FAILED',s['fold'],s['seed'])
for s in sorted(logs.glob('eval_*.json')):
 try: print(s.stem,json.loads(s.read_text()).get('exit_code','active'))
 except ValueError: pass
