#!/usr/bin/env python3
"""Independent replay of native-only expanded CNN. No imports from B trainer or evaluator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yaml

SEEDS = (260730,20260731,314159)
KEYS = ['fold','sequence_id','window_id','seed']
FIX = ['window_start','window_end','duration','start_source_event_index','end_source_event_index','events_native','events_unseen','delta_h_physics','reference_m']
PRED = ['a_native_m','b_native_m','b_unseen_m','c5_native_m','c4_native_m','c4_unseen_m']
HASH_A_C5='372efce618ce1b7b56742749d8d863e77384de46a278762e9928ea6813b32651'
HASH_C4='a38af108e850184f7e42fa581d544c6d14f32db3c6976594c3e3a51606254ff7'
FAIR='4be38fb62a7f09d687421b2ef2a5099e65605599d98f4cb2967ab4583a19b140'

def ok(yes,what):
    if not yes: raise ValueError(what)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''): h.update(x)
    return h.hexdigest()
def js(p): return json.loads(Path(p).read_text())
def same(x,y,why,atol=1e-10):
    np.testing.assert_allclose(np.asarray(x,dtype='float64'),np.asarray(y,dtype='float64'),rtol=0,atol=atol,equal_nan=False,err_msg=why)
def by_id(df):
    ok(not df[KEYS].isna().any().any() and not df.duplicated(KEYS).any(),'duplicate or empty key')
    return df.set_index(KEYS).sort_index()
def get_archives(a,c):
    ok(sha(a)==HASH_A_C5 and sha(c)==HASH_C4,'historical prediction archive hash mismatch')
    ac=by_id(pd.read_parquet(a))
    hold=by_id(pd.read_parquet(c))
    ok(ac.index.equals(hold.index),'historical arms on different physical/seed keys')
    for n in ('window_start','window_end','delta_h_physics'): same(ac[n],hold[n],n,0)
    same(ac.delta_h_reference,hold.reference_m,'historical labels',0)
    return ac,hold

def fit_audit(work,repo):
    folds=yaml.safe_load((repo/'splits/advio_grouped_cv.yaml').read_text())['folds']
    manifest=js(work/'inputs/ready.json')
    ok(manifest['views']==manifest['training_views']==['native'] and manifest['label_columns_read']==[],'input manifest')
    for f,h in manifest['files_sha256'].items(): ok(sha(work/'inputs'/f)==h,f)
    raw=np.load(work/'inputs/scalar.npy',mmap_mode='r')[:,0]
    imu=np.load(work/'inputs/imu.npy',mmap_mode='r')
    obs=pd.read_parquet(work/'inputs/observations.parquet')
    ok(raw.shape==(len(obs),34) and imu.shape==(len(obs),120,6) and not obs.duplicated('window_id').any(),'cached features')
    ok(np.isfinite(raw).all() and (raw[:,15]==-1).all(),'non-native cached scalar descriptor')
    ix=obs.set_index('window_id').assign(_row=np.arange(len(obs)))
    folds_out=[]
    for n,f in enumerate(folds):
        path=work/f'inputs/fold_{n}/training_normalizer.json'
        norm=js(path); prep=js(path.with_name('prepare.json'))
        s,v,t=[set(f[x+'_groups']) for x in ('train','validation','test')]
        ok(not(s&v or s&t or t&v) and len(s|v|t)==23,'split overlap')
        # Read the *fold-specific* eligible raw window ID set, not the pooled cache membership.
        native=[('sampling_view','=','native'),('supported','=',True),('window_kind','=','duration')]
        archive=repo/f'experiments/accuracy_upgrade/cache/dev/fold_{n}'
        training=pd.read_parquet(archive/'train_windows.parquet',columns=['sequence_id','window_id'],filters=native+[('train_stride_eligible','=',True)])
        validation=pd.read_parquet(archive/'validation_windows.parquet',columns=['sequence_id','window_id'],filters=native+[('requested_duration_s','=',16.)])
        ok(set(training.sequence_id)==s and set(validation.sequence_id)==v and not training.duplicated().any() and not validation.duplicated().any(),'train/validation roles')
        ids=sorted(training.window_id)
        ok(set(norm['train_groups'])==s and set(prep['validation']['groups'])==v and prep['augmentation']==prep['stored_views']==['native'],'scaler split provenance')
        ok(sha(path)==prep['normalizer_sha256'] and len(ids)==norm['fit_window_count'] and
           hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()==norm['train_window_ids_sha256'],'scaler training IDs')
        rows=ix.loc[ids,'_row'].to_numpy()
        x=np.asarray(raw[rows],dtype=np.float64); mu=x.mean(0); std=x.std(0); mask=std<1e-6
        same(mu,norm['scalar_mean'],'refitted mean',1e-10);same(std,norm['scalar_raw_std'],'refitted SD',1e-10)
        same(np.where(mask,1.,std),norm['scalar_std'],'scale',1e-10)
        ok(np.array_equal(mask,norm['scalar_mask']) and mask[15] and norm['scalar_feature_names'][15]=='view_target_rate_hz','mask')
        ip=repo/f'experiments/tian2026_cnn_bilstm_cross_dataset/normalization/fold{n}.json'
        inz=js(ip); old=np.asarray(imu[rows],dtype=np.float64)
        same(old.mean((0,1)),inz['mean'],'IMU channel means',5e-7); same(old.std((0,1)),inz['raw_population_std'],'IMU std',1e-6)
        ok(set(inz['train_groups'])==s and inz['fit_intervals']==len(ids),'IMU fit rows'); del old
        folds_out.append(dict(fold=n,n_train=len(ids),n_validation=len(validation),n_test_sequences=len(t),
               mask_indices=np.flatnonzero(mask).tolist(),mask_names=[nm for nm,b in zip(norm['scalar_feature_names'],mask) if b],
               exactly_constant_indices=np.flatnonzero(np.ptp(x,axis=0)==0).tolist(),scaler_sha256=sha(path),imu_sha256=sha(ip)))
    return folds,folds_out

def audit_runs(work,folds,folddata):
    fr=js(work/'results/freeze.json')
    ok(fr['duration_s']==16 and fr['training_views']==fr['scalar_normalizer_views']==['native'] and fr['bootstrap']['seed']==1100314 and fr['bootstrap']['draws']==10000,'frozen top-level protocol')
    output=[]
    for n,(f,derived) in enumerate(zip(folds,folddata)):
        fold=fr['folds'][n];ok(fold['fold']==n and set(fold['test_groups'])==set(f['test_groups']),'test role')
        for seed in SEEDS:
            rec=[it for it in fold['runs'] if it['seed']==seed];ok(len(rec)==1,'freeze seed');rec=rec[0]
            d=work/f'runs/fold{n}_seed{seed}'
            receipt=js(d/'complete.json')
            history=[json.loads(l) for l in (d/'epoch.jsonl').read_text().splitlines()]
            losses=[e['val_macro16_m'] for e in history]; nbar=len(history)
            ok(np.isfinite(losses).all() and [e['epoch'] for e in history]==list(range(1,nbar+1)) and nbar<=200,'epoch history')
            best=np.inf; best_ep=-1
            for e,loss in enumerate(losses,1):
                if loss<best-1e-12: best_ep=e;best=loss
            ok(receipt['best_epoch']==best_ep and receipt['epoch']==nbar and receipt['best']==best and (nbar==200 or nbar-best_ep==20),'validation selection')
            ok(rec['complete_sha256']==sha(d/'complete.json') and rec['checkpoint_sha256']==receipt['checkpoint_sha256']==sha(d/'best.pt'),'frozen model')
            ok(receipt['fold']==n and receipt['seed']==seed and receipt['train_windows']==derived['n_train'] and receipt['validation_windows']==derived['n_validation'] and
               receipt['parameter_count']==144353 and receipt['training_views']==receipt['normalizer_views']==['native'] and receipt['checkpoint_selection_view']=='native' and not receipt['outer_test_used_for_training'] and
               receipt['selection']=='inner-validation native 16-s sequence-macro RMSE' and receipt['fair_trainer_sha256']==FAIR and receipt['normalizer_sha256']==derived['scaler_sha256'] and receipt['imu_normalizer_sha256']==derived['imu_sha256'],'training configuration')
            ok(set(receipt['train_groups'])==set(f['train_groups']) and set(receipt['validation_groups'])==set(f['validation_groups']),'test leakage')
            output.append(dict(fold=n,seed=seed,best_epoch=best_ep,epochs=nbar,checkpoint_sha256=rec['checkpoint_sha256']))
    ok(len({x['checkpoint_sha256'] for x in output})==15,'duplicate checkpoints')
    return output

def raw_windows(repo,ref):
    b=ref.reset_index().query('seed==260730').set_index(['fold','window_id'])
    for n in range(5):
        base=repo/f'experiments/accuracy_upgrade/cache/final_locked/fold_{n}'
        raw=pd.read_parquet(base/'test_features.parquet',columns=['sequence_id','window_id','event_timestamp_s','event_pressure_pa'],filters=[('window_kind','=','duration'),('supported','=',True),('sampling_view','=','native'),('requested_duration_s','=',16.)]).set_index('window_id')
        gd=pd.read_parquet(base/'test_labels.parquet',columns=['window_id','delta_h_reference'],filters=[('sampling_view','=','native')]).set_index('window_id')
        sub=b.loc[n].sort_index();ok(raw.index.sort_values().equals(sub.index),'raw ID coverage')
        same(gd.loc[sub.index,'delta_h_reference'],sub.reference_m,'raw target',0)
        for u,r in raw.iterrows():
            t=r.event_timestamp_s;p=r.event_pressure_pa
            ix=np.unique(np.r_[0,np.flatnonzero(np.diff(np.floor((t-t[0])*.75+1e-12))),len(t)-1])
            o=sub.loc[u]
            ok(o.sequence_id==r.sequence_id and o.events_native==len(t) and o.events_unseen==len(ix) and
               o.window_start==t[0] and o.window_end==t[-1],'raw retained events / endpoints')
            same(o.delta_h_physics,287.05*288.15/9.80665*np.log(p[0]/p[-1]),'raw hypsometric baseline')

def check_tables(results,folds,a,c):
    ac,old=get_archives(a,c)
    scored=by_id(pd.read_parquet(results/'scored_windows.parquet'))
    blind=by_id(pd.read_parquet(results/'blind_paired_predictions.parquet'))
    seal=js(results/'blind_receipt.json'); end=js(results/'complete.json')
    ok(seal['blind_sha256']==sha(results/'blind_paired_predictions.parquet') and seal['freeze_sha256']==sha(results/'freeze.json') and
       seal['n_rows']==9771 and not seal['archived_comparison_read_before_prediction'] and not seal['outer_labels_read_before_prediction'],'blind seal')
    ok(not {'reference_m','delta_h_reference','a_native_m','c5_native_m','c4_native_m'}&set(blind),'blind leaked target/prior forecasts')
    for name,digest in end['file_sha256'].items(): ok(sha(results/name)==digest,'output '+name)
    ok(ac.index.equals(blind.index) and ac.index.equals(scored.index) and len(scored)==3257*3,'physical key/seed alignment')
    frame=scored.reset_index(); ok(frame.window_id.nunique()==3257 and frame.sequence_id.nunique()==23 and (frame.groupby('window_id').seed.nunique()==3).all(),'incomplete window/seed support')
    ok((frame.groupby('window_id')[FIX+['fold','sequence_id']].nunique()==1).all().all(),'seed-dependent metadata')
    for n,f in enumerate(folds): ok(set(frame[frame.fold==n].sequence_id)==set(f['test_groups']),'outer identities')
    for k in FIX: same(scored[k],old[k],k,0)
    for x,y in [('a_native_m','baseline_prediction_m'),('c5_native_m','fair_cnn_m')]:same(scored[x],ac[y],x,0)
    for x,y in [('c4_native_m','cnn_native_m'),('c4_unseen_m','cnn_unseen_m')]:same(scored[x],old[y],x,0)
    for x in ['b_native_m','b_unseen_m']:
        y=x if x in blind else 'cnn_'+x[2:]
        same(scored[x],blind[y],x,0)
    ok(np.isfinite(frame[PRED+FIX]).all().all(),'nonfinite outputs')
    return frame

def derive(frame):
    rows=[]
    def err(p,y):return np.sqrt(np.mean((p-y)**2,axis=0))
    for (f,s),group in frame.groupby(['fold','sequence_id']):
        # Shape = ordered physical windows x three independent seeds.
        def matrix(v): return group.pivot(index='window_id',columns='seed',values=v)[list(SEEDS)].to_numpy(dtype=np.float64)
        y=matrix('reference_m');p={k:matrix(k) for k in PRED+['delta_h_physics']}
        for est,select in [('ensemble',lambda a:a.mean(1,keepdims=True)),('mean_of_seed_metrics',lambda a:a),*[(f'seed_{v}',lambda a,i=i:a[:,[i]]) for i,v in enumerate(SEEDS)]]:
            Y=select(y); D={k:select(a) for k,a in p.items()}; out={}
            for k in PRED:out[k[:-2]+'_rmse_m']=err(D[k],Y).mean()
            out['physics_rmse_m']=err(D['delta_h_physics'],Y).mean()
            for m in ('b','c4'):
                out[m+'_delta_rmse_m']=out[m+'_unseen_rmse_m']-out[m+'_native_rmse_m']
                out[m+'_shift_m']=float(np.abs(D[m+'_unseen_m']-D[m+'_native_m']).mean(0).mean())
                out[m+'_signed_shift_m']=float((D[m+'_unseen_m']-D[m+'_native_m']).mean(0).mean())
            for m1,m2,tail in [('b','a','native_rmse_m'),('c5','b','native_rmse_m'),('c5','a','native_rmse_m'),('c4','b','native_rmse_m'),('c4','b','unseen_rmse_m'),('c4','b','delta_rmse_m'),('c4','b','shift_m'),('c4','b','signed_shift_m')]:
                out[f'{m1}_minus_{m2}_{tail}']=out[m1+'_'+tail]-out[m2+'_'+tail]
            rows.append(dict(estimand=est,fold=f,sequence_id=s,n_windows=Y.shape[0],**out))
    return pd.DataFrame(rows).sort_values(['estimand','sequence_id'])

def summarize(per,results=None):
    published_pts=set(per)-{'estimand','sequence_id','fold','n_windows','b_signed_shift_m','c4_signed_shift_m','c4_minus_b_signed_shift_m'}
    if results:
        obs=pd.read_csv(results/'paired_per_sequence.csv').set_index(['estimand','sequence_id']).sort_index()
        got=per.set_index(['estimand','sequence_id']).sort_index()
        ok(obs.index.equals(got.index) and set(obs)==published_pts|{'fold','n_windows'},'per-sequence table schema')
        same(obs,got[list(obs)],'sequence metrics')
        summary=pd.read_csv(results/'paired_summary.csv').set_index('estimand').sort_index()
    ix=np.random.default_rng(1100314).integers(23,size=(10000,23))
    prim=None
    for tag,sub in per.groupby('estimand'):
        sub=sub.sort_values('sequence_id')
        row=dict(n_sequences=23,n_windows=int(sub.n_windows.sum()))
        for metric in sorted(published_pts):
            x=sub[metric].to_numpy()
            row[metric]=float(x.mean())
            a,b=np.percentile(x[ix].mean(axis=1),[2.5,97.5]);row[metric+'_ci025']=float(a);row[metric+'_ci975']=float(b)
            if '_minus_' in metric:
                row[metric+'_n_lower']=int(sum(x<0));row[metric+'_n_tied']=int(sum(x==0))
        if results:
            ok(set(row)==set(summary.columns),'summary schema')
            same(summary.loc[tag,list(row)],list(row.values()),'global paired bootstrap/sequence counts')
        if tag=='mean_of_seed_metrics':
            prim=row
            # Prediction signed shift differs from signed change in RMSE.
            row['b_signed_prediction_shift_m']=float(sub.b_signed_shift_m.mean())
            row['c4_signed_prediction_shift_m']=float(sub.c4_signed_shift_m.mean())
    if prim:
        same([prim[c] for c in ('a_native_rmse_m','c5_native_rmse_m','c4_native_rmse_m','c4_unseen_rmse_m','physics_rmse_m')],
             [.4266793606519478,.3577315497545013,.3545758945499687,.35317102585476035,.42193895447512647],'published primary anchors')
    return prim

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True);p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--ac5',type=Path);p.add_argument('--c4',type=Path);p.add_argument('--receipt',type=Path)
    p.add_argument('--fit-only',action='store_true',help='Reconstruct preprocessing without labels/outer-test files')
    p.add_argument('--tables-only',action='store_true',help='Recompute all numeric results from permitted local copies; needs split file and the historical predictions only')
    a=p.parse_args();ok(not(a.fit_only and a.tables_only),'choose one mode');repo=a.repo.resolve(); work=a.work.resolve()
    if a.tables_only:
        folds=yaml.safe_load((repo/'splits/advio_grouped_cv.yaml').read_text())['folds'];detail=[]
    else: folds,detail=fit_audit(work,repo)
    receipt=dict(verified=True,created_utc=datetime.now(timezone.utc).isoformat(),verifier_sha256=sha(__file__),verified_native_training_scales=detail)
    if not a.fit_only:
        results=work/'results'
        prior_a=a.ac5 or repo/'experiments/mst_resub_20261125/results/cnn/results/window_predictions.parquet'
        prior_c=a.c4 or repo/'experiments/mst_cnn_holdout_20261206/work/results/scored_windows.parquet'
        frame=check_tables(results,folds,prior_a,prior_c)
        verified=summarize(derive(frame),results)
        receipt.update(n_unique_windows=3257,n_window_seed_pairs=len(frame),n_sequences=23,bootstrap_replicates=10000,
                       bootstrap_seed=1100314,bootstrap_unit='complete sequence',source_hashes={'ac5':sha(prior_a),'c4':sha(prior_c)},
                       independently_recomputed_primary=verified,verified_new_artifacts=js(results/'complete.json')['file_sha256'])
        if not a.tables_only:
            receipt['verified_checkpoint_selection']=audit_runs(work,folds,detail)
            raw_windows(repo,by_id(frame))
            receipt['raw_source_label_and_endpoint_check']=True
    if a.receipt:
        tmp=a.receipt.with_name(a.receipt.name+'.partial');tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        os.replace(tmp,a.receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('verified_checkpoint_selection','verified_new_artifacts')},allow_nan=False,indent=2))
if __name__=='__main__': main()
