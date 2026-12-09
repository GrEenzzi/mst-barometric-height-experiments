"""Independent blind paired inference for the frozen original CNN (ADVIO).
No test labels or archived predictions are opened. No model is retrained."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, hashlib, json, sys, platform, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
import yaml

SEEDS = [260730,20260731,314159]
MANIFEST_SHA = '7112496329f5469959edbbf173eff8cd24db6ddc80fea47ff69577555a4d9281'
SPLITS_SHA = '2f4413579815f4a5ed3769a98ff0df63d561246c38cb430b5ba8d343fb466012'
FIELDS = ['fold_id','sequence_id','window_id','window_start','window_end','start_source_event_index','end_source_event_index','duration','delta_h_physics','event_timestamp_s','event_pressure_pa','native_event_count','target_rate_hz','p_start','p_end']
FILTERS = [('window_kind','=','duration'),('supported','=',True),('sampling_view','=','native'),('requested_duration_s','=',16.)]
def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as s:
        for b in iter(lambda:s.read(2**20),b''): h.update(b)
    return h.hexdigest()
def array_sha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def writej(p,x): p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def check(test,why):
    if not test: raise ValueError(why)
def now(): return datetime.now(timezone.utc).isoformat()

def retain(t, rate):
    if rate is None: return np.arange(len(t),dtype=np.int64)
    bins = np.floor((t-t[0])/(1.0/rate)+1e-12).astype('int64')
    # Last observed event per occupied bin, with both original endpoints retained.
    return np.unique(np.r_[0,np.flatnonzero(np.diff(bins)),len(t)-1]).astype('int64')
def physics(p):
    return -(287.05*288.15/9.80665)*np.log(p[-1]/p[0])
def build(n,f,base,ds,ipath):
    native = pd.read_parquet(base/f'final_locked/fold_{n}/test_features.parquet',columns=FIELDS,filters=FILTERS)
    # Follow the archived CNN's original batch ordering for numerical replay.
    native=native.sort_values(['sequence_id','window_start','window_id']).reset_index(drop=True)
    check(set(native.sequence_id)==set(f['test_groups']) and native.window_id.is_unique and set(native.fold_id)=={f['fold_id']},'invalid outer fold')
    stores=[ds.SensorStore(base/'sensors'),ds.SensorStore(base/'sensors')]
    norm=ds.ChannelNormalizer.from_json(ipath)
    imus=[[],[]]; phys=[[],[]]; records=[]
    for row in native.itertuples(index=False):
        t=np.asarray(row.event_timestamp_s,dtype=np.float64); p=np.asarray(row.event_pressure_pa,dtype=np.float64)
        check(len(t)==len(p)==row.native_event_count and len(t)>=2 and np.all(np.isfinite(t)) and np.all(np.isfinite(p)) and np.all(p>0) and (np.diff(t)>0).all(),'invalid raw events')
        check(row.target_rate_hz==-1 and t[0]==row.window_start and t[-1]==row.window_end and p[0]==row.p_start and p[-1]==row.p_end,'invalid native endpoints')
        rr=[]; vvfp=[]; vvpar=[]; vvimu=[]
        for j,rate in enumerate((None,.75)):
            ix=retain(t,rate); tt=t[ix]; pp=p[ix]
            check(ix[0]==0 and ix[-1]==len(t)-1 and (np.diff(ix)>0).all(),'failed pressure retention')
            # Build each view from its retained observation timestamps and values.
            # Two independent IMU extraction calls, even though their endpoints agree.
            seq,why=ds.interval_sequence(stores[j],row.sequence_id,float(tt[0]),float(tt[-1]))
            check(seq is not None and seq.shape==(120,6) and np.isfinite(seq).all(),f'{row.window_id}: {why}')
            fixed=float(physics(pp)); check(np.isclose(fixed,row.delta_h_physics,rtol=0,atol=1e-8),'physics vs locked observations')
            imus[j].append(seq); phys[j].append(fixed); rr.append(ix); vvfp.append(fixed);vvimu.append(array_sha(seq))
            vvpar.append([float(tt[0]),float(tt[-1]),float(pp[0]),float(pp[-1])])
        check(vvpar[0]==vvpar[1] and vvimu[0]==vvimu[1] and vvfp[0]==vvfp[1],'unexpected input mismatch across views')
        records.append(dict(fold=n,sequence_id=row.sequence_id,window_id=row.window_id,window_start=row.window_start,window_end=row.window_end,
            duration=row.duration,start_source_event_index=row.start_source_event_index,end_source_event_index=row.end_source_event_index,
            delta_h_physics=row.delta_h_physics,physics_native_m=vvfp[0],physics_unseen_m=vvfp[1],p_start=row.p_start,p_end=row.p_end,
            events_native=len(rr[0]),events_unseen=len(rr[1]),unseen_retained_local_indices=rr[1].tolist(),
            imu_native_sha256=vvimu[0],imu_unseen_sha256=vvimu[1],event_times_native_sha256=array_sha(t),
            event_times_unseen_sha256=array_sha(t[rr[1]]),pressure_native_sha256=array_sha(p),pressure_unseen_sha256=array_sha(p[rr[1]])))
    return (pd.DataFrame(records),[norm.transform(np.stack(x)) for x in imus],[np.asarray(x,np.float32) for x in phys])

@torch.inference_mode()
def forward(model,x,p,device):
    out=[]; calls=0
    for i in range(0,len(p),128):
        imu=torch.from_numpy(x[i:i+128]).to(device)
        fixed=torch.from_numpy(p[i:i+128]).to(device)
        out.append((fixed+model(imu)).cpu().numpy()); calls+=1
    return np.concatenate(out),calls

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','cnn','out'): ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    a=ap.parse_args(); repo,cnn,out=[p.resolve() for p in (a.repo,a.cnn,a.out)]
    out.mkdir(parents=True,exist_ok=True)
    check(not any(out.iterdir()),'output directory must be fresh')
    check(a.device!='cuda' or torch.cuda.is_available(),'requested GPU is unavailable')
    start=time.monotonic()
    mf=cnn/'baseline_freeze_manifest.sha256'; split=repo/'splits/advio_grouped_cv.yaml'
    check(sha(mf)==MANIFEST_SHA and sha(split)==SPLITS_SHA,'wrong archive or fold digest')
    allowed=set(['baseline_protocol.yaml','src/common.py','src/dataset_interval_sequence.py','src/model_tian2026_cnn_bilstm.py','src/train_baseline.py','src/eval_advio.py'])
    allowed.update(f'normalization/fold{n}.json' for n in range(5))
    allowed.update(f'checkpoints/fold{n}_seed{s}.pt' for n in range(5) for s in SEEDS)
    manifest={line.split('  ',1)[1]:line.split('  ',1)[0] for line in mf.read_text().splitlines() if line.strip()}
    frozen={r:sha(cnn/r) for r in sorted(allowed)}; check(all(manifest.get(r)==h for r,h in frozen.items()),'frozen asset mismatch')
    folds=yaml.safe_load(split.read_text()); folds=folds['folds'] if isinstance(folds,dict) else folds
    check(len(folds)==5 and len({str(seq) for f in folds for seq in f['test_groups']})==23 and sum(len(f['test_groups']) for f in folds)==23,'invalid test folds')
    for n,f in enumerate(folds):
        q=json.loads((cnn/f'normalization/fold{n}.json').read_text())
        check(set(q['train_groups'])==set(f['train_groups']) and set(q['outer_test_groups_excluded'])==set(f['test_groups']) and not(set(f['train_groups'])&set(f['test_groups'])),'normalization population mismatch')
    writej(out/'freeze.json',dict(created_utc=now(),baseline_manifest_sha256=sha(mf),split_sha256=sha(split),frozen_files_sha256=frozen,script_sha256=sha(Path(__file__)),epochs_trained=0,training_view='native only',checkpoints=15,model='original 135649-parameter CNN-BiLSTM; no 34-feature branch',seeds=SEEDS,test_columns_read=FIELDS,deterministic_held_rate_hz=.75,separate_view_forward_passes=True,folds=folds,batch_size=128))
    sys.path.insert(0,str(cnn/'src'))
    import dataset_interval_sequence as ds
    from model_tian2026_cnn_bilstm import Tian2026CNNBiLSTMCF, parameter_count
    # Match the original eval_advio.py process, which leaves the GPU math backend at its defaults.
    # A separate strict-FP32 two-view run is retained as a sensitivity and independent replay check.
    print('PyTorch backend settings',dict(deterministic=torch.are_deterministic_algorithms_enabled(),cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32),flush=True)
    torch.set_num_threads(2)
    base=repo/'experiments/accuracy_upgrade/cache'
    metas=[]; preds=[]; reports=[]
    for n,f in enumerate(folds):
        imupath=cnn/f'normalization/fold{n}.json'
        check(sha(imupath)==frozen[f'normalization/fold{n}.json'],'changed normalizer')
        m,x,p=build(n,f,base,ds,imupath);metas.append(m)
        rec=dict(fold=n,n_windows=len(m),native_normalized_imu_sha256=array_sha(x[0]),unseen_normalized_imu_sha256=array_sha(x[1]),native_physics_float32_sha256=array_sha(p[0]),unseen_physics_float32_sha256=array_sha(p[1]),runs=[])
        for s in SEEDS:
            ckfile=f'checkpoints/fold{n}_seed{s}.pt'; cpath=cnn/ckfile
            check(sha(cpath)==frozen[ckfile],'changed checkpoint')
            ck=torch.load(cpath,map_location='cpu',weights_only=False)
            check(ck['fold']==n and ck['seed']==s,'checkpoint identity')
            model=Tian2026CNNBiLSTMCF().to(a.device);model.load_state_dict(ck['model_state_dict'],strict=True);model.eval()
            check(parameter_count(model)==135649,'wrong architecture')
            sub=m[['fold','sequence_id','window_id','window_start','window_end','start_source_event_index','end_source_event_index','duration','delta_h_physics','events_native','events_unseen']].copy()
            sub['seed']=s;run=dict(seed=s)
            for j,v in enumerate(['native','unseen']):
                yp,batches=forward(model,x[j],p[j],a.device)
                check(len(yp)==len(m) and np.isfinite(yp).all(),'incomplete/nonfinite predictions')
                sub['a_'+v+'_m']=yp;run[v+'_forward_batches']=batches;run[v+'_prediction_float32_sha256']=array_sha(yp)
            preds.append(sub);rec['runs'].append(run)
        reports.append(rec)
        print(f"finished fold {n}, {len(m)} windows, 3 seeds, 2 views",flush=True)
    m=pd.concat(metas,ignore_index=True);y=pd.concat(preds,ignore_index=True)
    check(len(m)==3257 and m.window_id.is_unique and m.sequence_id.nunique()==23 and len(y)==9771 and not y.duplicated(['fold','sequence_id','window_id','seed']).any(),'incomplete inventory')
    check((m.events_unseen<=m.events_native).all() and (m.events_unseen<m.events_native).any(),'no observed pressure thinning')
    ip=out/'input_windows.parquet'; yp=out/'blind_predictions.parquet'
    m.to_parquet(ip,index=False);y.to_parquet(yp,index=False)
    writej(out/'blind_receipt.json',dict(sealed_utc=now(),seconds=round(time.monotonic()-start,3),device=a.device,gpu=torch.cuda.get_device_name(0) if a.device=='cuda' else None,
        python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),pandas=pd.__version__,numpy=np.__version__,
        labels_read=False,prior_predictions_read=False,split_sha256=sha(split),freeze_sha256=sha(out/'freeze.json'),script_sha256=sha(Path(__file__)),
        input_windows_sha256=sha(ip),blind_predictions_sha256=sha(yp),backend='original eval_advio defaults',cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,n_windows=len(m),n_prediction_pairs=len(y),n_sequences=int(m.sequence_id.nunique()),n_windows_thinned=int((m.events_unseen<m.events_native).sum()),n_native_events=int(m.events_native.sum()),n_unseen_events=int(m.events_unseen.sum()),max_abs_paired_shift_m=float((y.a_native_m-y.a_unseen_m).abs().max()),reports=reports))
    print('SEALED',sha(yp),flush=True)
if __name__=='__main__': main()
