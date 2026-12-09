"""Blind paired evaluation of a frozen GRU-PPN, original PPN and augmented CNN holdouts.

The new predictions use the same verified sensor-only view builder as the
archived CNN holdout. Original labels and historical predictions enter only
after saving and hashing all 15 new models' paired forecasts.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml

KEY = ['fold', 'sequence_id', 'window_id']
PAIR = KEY + ['seed']
COMMON = ['window_start', 'window_end', 'start_source_event_index', 'end_source_event_index',
          'duration', 'delta_h_physics', 'events_native', 'events_unseen']
VIEWS = ('native', 'unseen')
SEEDS = (260730, 20260731, 314159)
TRAIN = ('native', 'causal_0p5hz', 'causal_0p25hz', 'random_thinning')
NORM_VIEWS = TRAIN[:3]
MODELS = ('gru', 'ppn', 'cnn')
COEFF = [f'gru_{v}_{k}' for v in VIEWS for k in ['scale_delta','drift_rate_mps']]
METRICS = ('native_rmse_m', 'unseen_rmse_m', 'delta_rmse_m', 'paired_prediction_mae_m')
DRAWS = 10000
BOOTSTRAP_SEED = 1100314
SPLIT_SHA = '2f4413579815f4a5ed3769a98ff0df63d561246c38cb430b5ba8d343fb466012'
HELPER_SHA = 'a47ec6bd8cb99c40da72f1d8f934ac236cd7de0e6ced014c491828891876678c'
ARCHIVE_SHA = {
    'scored_windows.parquet': 'a38af108e850184f7e42fa581d544c6d14f32db3c6976594c3e3a51606254ff7',
    'paired_summary.csv': '176159ff3c602f5aeefa9bb4875940ff1832f64677ef6d547b0be0b79e15ba5d',
    'paired_per_sequence.csv': '52b45fb795e9c2c2cbe23e0ebcefb14c63bd87ee4da2d01896bc029a71f71079'
}

def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(source.read()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def archived_helper(path):
    if sha(path) != HELPER_SHA:
        raise ValueError('Archived holdout evaluator differs')
    spec = importlib.util.spec_from_file_location('archive_cnn_holdout_evaluator', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper

def run_path(work, fold, seed):
    return work/'checkpoints/focused_full/ppn_affine'/fold['fold_id']/f'seed_{seed}'/'L0'

def freeze(repo, work, folds, helper, old):
    """Inspect only the training records, locked split and preparation state."""
    reg = {
        'study': 'single-layer 6-to-8 GRU appended to 34-scalar PPN-Affine',
        'seeds': list(SEEDS), 'train_views': list(TRAIN), 'normalizer_views': list(NORM_VIEWS),
        'withheld_rule': 'causal_0p75hz', 'beta': 1.0, 'duration_s': 16,
        'checkpoint_selection': 'native 16-s inner-validation pooled RMSE, as in original PPN holdout',
        'primary': 'mean_of_seed_metrics', 'secondary': 'ensemble',
        'bootstrap': {'resampling_unit': 'complete sequence', 'draws': DRAWS, 'seed': BOOTSTRAP_SEED,
                      'limits': [.025,.975], 'multiplicity_adjustment': False},
        'freeze_before_any_new_test_inputs': True, 'split_sha256': SPLIT_SHA,
        'historical_comparator_sha256': ARCHIVE_SHA,
        'code_sha256': {n:sha(Path(__file__).with_name(n)) for n in
                        ['temporal_eval.py', 'gru_train.py','gru_ppn.py', 'imu_inputs.py']},
        'archived_cnn_feature_builder_sha256': HELPER_SHA,
        'folds': []}
    src = repo/'experiments/accuracy_upgrade'
    cnn = repo/'experiments/tian2026_cnn_bilstm_cross_dataset'
    for p in (src/'scripts/window_data.py', src/'scripts/models.py', src/'scripts/train_window.py', cnn/'src/dataset_interval_sequence.py'):
        reg['code_sha256'][p.name]=sha(p)
    inventory = read(old/'work/inputs/ready.json')
    if tuple(inventory['training_views']) != TRAIN or inventory['label_columns_read']:
        raise ValueError('Historical input preparation did not match the expected protocol')
    for number, fold in enumerate(folds):
        split = [set(fold[n+'_groups']) for n in ('train','validation','test')]
        if any(split[i] & split[j] for i,j in [(0,1),(0,2),(1,2)]):
            raise ValueError('A split shares sequences across roles')
        normalizer=work/'cache/dev'/f'fold_{number}'/'training_normalizer.json'
        imu_norm=cnn/f'normalization/fold{number}.json'
        normal_digest, imu_digest = sha(normalizer), sha(imu_norm)
        if normal_digest != inventory['ppn_normalizer_sha256'][number]:
            raise ValueError('New scalar training normalizer differs from original same-fold PPN holdout')
        if any(set(read(p)['train_groups'])!=split[0] for p in (normalizer,imu_norm)):
            raise ValueError('The scalar and IMU normalizers must be fitted on training sequences')
        entry = {'number':number,'id':fold['fold_id'],'test_groups': sorted(split[2]),'runs':[],
                 'scalar_normalizer_sha256':normal_digest,'imu_normalizer_sha256':imu_digest}
        for seed in SEEDS:
            run=run_path(work,fold,seed)
            receipt_path=run/'gru_complete.json'
            receipt=read(receipt_path)
            ckpt=run/'best_checkpoint.pt'
            expected={'fold':number,'seed':seed,'scalar_normalizer_sha256':normal_digest,
                      'imu_normalizer_sha256':imu_digest,'checkpoint_sha256':sha(ckpt),
                      'checkpoint_selection_view':'native','beta':1.,'count_estimation_path':7682,
                      'parameter_count_including_variance':7747, 'outer_test_access':False, 'perfloc_access':False,
                      'checkpoint_criterion':'pooled native inner-validation 16-s RMSE',
                      'prepare_sha256':sha(normalizer.parent/'prepare.json'), 'split_sha256':SPLIT_SHA,
                      'validation_prediction_sha256':sha(run/'validation_predictions.parquet')}
            if not all(receipt.get(k)==v for k,v in expected.items()) or tuple(receipt['training_views'])!=TRAIN:
                raise ValueError(f'Run did not meet locked selection/model requirements: {run}')
            if (tuple(receipt['normalizer_views'])!=NORM_VIEWS or set(receipt['train_sequences'])!=split[0]
                    or set(receipt['validation_sequences'])!=split[1] or not all(
                        reg['code_sha256'].get(k)==v for k,v in receipt['model_source_sha256'].items())):
                raise ValueError(f'Unverified preprocessing/model/selection data in {run}')
            entry['runs'].append({'seed':seed,'checkpoint_sha256':expected['checkpoint_sha256'],
                                  'complete_sha256':sha(receipt_path)})
        reg['folds'].append(entry)
    test_groups=[s for f in folds for s in f['test_groups']]
    if len(folds)!=5 or len(test_groups)!=23 or len(set(test_groups))!=23:
        raise ValueError('Expected disjoint 23-sequence coverage across five folds')
    helper.seal_json(work/'results/freeze.json',reg)
    return reg

@torch.inference_mode()
def blind_predict(repo, work, old, helper, folds, protocol, device):
    src = repo/'experiments/accuracy_upgrade/scripts'
    cnn = repo/'experiments/tian2026_cnn_bilstm_cross_dataset'
    sys.path.insert(0,str(src))
    from gru_ppn import load_model
    from imu_inputs import ImuBank
    wd=helper.archived_module(src,'window_data')
    ds=helper.archived_module(cnn/'src','dataset_interval_sequence')
    def tensor(value):
        return torch.as_tensor(np.asarray(value,np.float32),device=device)
    parts=[]
    for n,fold in enumerate(folds):
        entry=protocol['folds'][n]
        meta,raw,imu=helper.load_inputs(repo,n,fold,wd,ds,old/'work')
        pnorm=work/'cache/dev'/f'fold_{n}'/'training_normalizer.json'
        inorm=cnn/f'normalization/fold{n}.json'
        if sha(pnorm)!=entry['scalar_normalizer_sha256'] or sha(inorm)!=entry['imu_normalizer_sha256']:
            raise ValueError('Post-freeze normalizer differs')
        norm=wd.WindowNormalizer.load(pnorm)
        if tuple(norm.scalar_feature_names)!=tuple(wd.SCALAR_FEATURE_NAMES):
            raise ValueError('Scalar features differ from training')
        scalars=[tensor(norm.scalar(raw[:,i])) for i in range(2)]
        cnn_input=ds.ChannelNormalizer.from_json(inorm).transform(imu)
        fit_input=ImuBank(repo,n).lookup(meta.window_id.tolist())
        if not np.array_equal(np.asarray(fit_input),cnn_input):
            raise ValueError('Training-side and independent CNN ordered IMU builders disagree')
        ordered=tensor(cnn_input)
        phy=tensor(meta.delta_h_physics.to_numpy())
        duration=tensor(meta.duration.to_numpy())
        for record in entry['runs']:
            seed=record['seed']
            ckpt=run_path(work,fold,seed)/'best_checkpoint.pt'
            if sha(ckpt)!=record['checkpoint_sha256']:
                raise ValueError('Changed model after freeze')
            model=load_model(ckpt,device).to(device).eval()
            count=sum(p.numel() for p in model.parameters() if p.requires_grad)
            if count!=7747:
                raise ValueError(f'Unexpected model parameters including variance head: {count}')
            frame=meta.assign(seed=seed)
            for view,scalar in zip(VIEWS,scalars):
                predictions=[]; scales=[]; rates=[]
                for start in range(0,len(meta),128):
                    ix=slice(start,start+128)
                    out=model(scalar[ix],ordered[ix],phy[ix],duration[ix])
                    coeff,rate=out.parameters['scale_delta'],out.parameters['drift_rate_mps']
                    predicted=(1.+coeff)*phy[ix]+rate*duration[ix]
                    if (torch.any(coeff.abs()>.15+1e-6) or torch.any(rate.abs()>.05+1e-6)
                            or not torch.allclose(predicted,out.prediction,rtol=2e-6,atol=2e-6)):
                        raise ValueError('Output does not satisfy the affine pressure measurement model')
                    predictions.append(out.prediction.cpu().numpy())
                    scales.append(coeff.cpu().numpy()); rates.append(rate.cpu().numpy())
                frame['gru_'+view+'_m']=np.concatenate(predictions)
                frame['gru_'+view+'_scale_delta']=np.concatenate(scales)
                frame['gru_'+view+'_drift_rate_mps']=np.concatenate(rates)
            parts.append(frame)
    combined=pd.concat(parts,ignore_index=True)
    helper.validate_inventory(combined,folds)
    return combined

def match_and_score(blind,repo,old_results,folds,helper):
    """This stage alone opens the archived model outputs and reference values."""
    for n, expected in ARCHIVE_SHA.items():
        if sha(old_results/n)!=expected:
            raise ValueError('Changed frozen comparison artifact '+n)
    cmp=pd.read_parquet(old_results/'scored_windows.parquet',columns=PAIR+COMMON+['reference_m']+
                        [m+'_'+v+'_m' for m in ['ppn','cnn'] for v in VIEWS])
    merged=blind.merge(cmp,on=PAIR,how='outer',validate='one_to_one',suffixes=('','_prior'),indicator=True)
    if not merged.pop('_merge').eq('both').all():
        raise ValueError('Different test keys across models')
    for n in COMMON:
        if not np.array_equal(merged[n],merged.pop(n+'_prior')):
            raise ValueError('Historical physical intervals differ: '+n)
    original_labels=[]; hashes={}
    for n in range(len(folds)):
        path=repo/f'experiments/accuracy_upgrade/cache/final_locked/fold_{n}/test_labels.parquet'
        ids=merged.loc[merged.fold.eq(n),'window_id'].unique().tolist()
        label=pd.read_parquet(path,columns=['window_id','delta_h_reference'],
                              filters=[('sampling_view','=','native'),('window_id','in',ids)])
        if len(label)!=len(ids) or label.window_id.duplicated().any():
            raise ValueError('Expected one native reference per physical interval')
        original_labels.append(label.assign(fold=n))
        hashes[n]=sha(path)
    merged=merged.merge(pd.concat(original_labels),on=['fold','window_id'],how='left',validate='many_to_one')
    if not np.array_equal(merged.pop('delta_h_reference'),merged.reference_m):
        raise ValueError('Reference differs from source')
    helper.validate_inventory(merged,folds)
    return merged, hashes

def sequence_scores(frame):
    records=[]
    for seq,g in frame.groupby('sequence_id',sort=True):
        ref=g.reference_m.to_numpy(np.float64)
        def rmse(col):
            return float(np.sqrt(np.square(g[col].to_numpy(np.float64)-ref).mean()))
        r={'sequence_id':seq,'fold':int(g.fold.iloc[0]),'n_windows':len(g),'physics_rmse_m':rmse('delta_h_physics'),
           'identical_retention_fraction':float((g.events_native==g.events_unseen).mean())}
        for m in MODELS:
            for v in VIEWS:
                r[f'{m}_{v}_rmse_m']=rmse(f'{m}_{v}_m')
                r[f'{m}_minus_physics_{v}_rmse_m']=r[f'{m}_{v}_rmse_m']-r['physics_rmse_m']
            r[m+'_delta_rmse_m']=r[m+'_unseen_rmse_m']-r[m+'_native_rmse_m']
            r[m+'_paired_prediction_mae_m']=np.abs(g[m+'_unseen_m'].to_numpy(np.float64)-g[m+'_native_m'].to_numpy(np.float64)).mean()
        for x,y in [('gru','ppn'),('gru','cnn'),('cnn','ppn')]:
            for metric in METRICS:
                r[f'{x}_minus_{y}_{metric}']=r[x+'_'+metric]-r[y+'_'+metric]
        records.append(r)
    return pd.DataFrame(records)

def summarize(scored):
    keys=['fold','sequence_id','n_windows']
    seeds=pd.concat([sequence_scores(scored.loc[scored.seed.eq(s)]).assign(estimand=f'seed_{s}') for s in SEEDS],
                    ignore_index=True)
    metric=[n for n in seeds if n not in [*keys,'estimand']]
    primary=seeds.groupby(keys,as_index=False,sort=True)[metric].mean().assign(estimand='mean_of_seed_metrics')
    pred=[f'{m}_{v}_m' for m in MODELS for v in VIEWS]
    ensemble=scored.astype({n:np.float64 for n in pred}).groupby(KEY,as_index=False,sort=True).agg(
        {**{n:'first' for n in [*COMMON,'reference_m']},**{n:'mean' for n in pred}})
    seq=pd.concat([primary,sequence_scores(ensemble).assign(estimand='ensemble'),seeds],ignore_index=True)
    summary=[]
    for kind,g in seq.groupby('estimand',sort=False):
        g=g.sort_values('sequence_id')
        if len(g)!=23 or g.n_windows.sum()!=3257:
            raise ValueError('Wrong number of complete sequences/windows')
        samples=np.random.default_rng(BOOTSTRAP_SEED).integers(len(g),size=(DRAWS,len(g)))
        r={'estimand':kind,'n_sequences':23,'n_windows':3257}
        for name in metric:
            v=g[name].to_numpy(np.float64)
            r[name]=v.mean()
            r[name+'_ci025'],r[name+'_ci975']=np.quantile(v[samples].mean(axis=1),[.025,.975])
            if '_minus_' in name:
                r[name+'_n_lower']=int((v<0).sum())
                r[name+'_n_tied']=int((v==0).sum())
        summary.append(r)
    return seq,pd.DataFrame(summary)

def check_replay(seq,summary,old_results):
    for name,table,idx in [('paired_summary.csv',summary,['estimand','n_sequences','n_windows']),
                           ('paired_per_sequence.csv',seq,['fold','sequence_id','n_windows','estimand'])]:
        old=pd.read_csv(old_results/name).set_index(idx).sort_index()
        new=table.set_index(idx).sort_index()
        if not old.index.equals(new.index):
            raise ValueError('Archived analysis unit mismatch: '+name)
        np.testing.assert_allclose(new[old.columns].to_numpy(),old.to_numpy(),rtol=0,atol=1e-10,
                                   err_msg='Historical baselines failed replay: '+name)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True,type=Path);parser.add_argument('--work',required=True,type=Path)
    parser.add_argument('--device',default='cuda');parser.add_argument('--freeze-only',action='store_true')
    a=parser.parse_args()
    repo,work=a.repo.resolve(),a.work.resolve()
    old=repo/'experiments/mst_cnn_holdout_20261206'
    exp=repo/'experiments/accuracy_upgrade'
    if work in (repo,exp,old) or any(p in work.parents for p in (exp,old)):
        raise ValueError('Use a fresh work folder')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    helper=archived_helper(old/'holdout_eval.py')
    split=repo/'splits/advio_grouped_cv.yaml'
    if sha(split)!=SPLIT_SHA:
        raise ValueError('Outer split differs from the archivally locked split')
    folds=yaml.safe_load(split.read_text())['folds']
    results=work/'results';results.mkdir(exist_ok=True,parents=True)
    with helper.exclusive(results/'eval.lock'):
        protocol=freeze(repo,work,folds,helper,old)
        if a.freeze_only:
            return
        completed=results/'complete.json'
        if completed.exists():
            if any(sha(results/n)!=h for n,h in read(completed)['file_sha256'].items()):
                raise ValueError('Sealed scores changed')
            print('Verified sealed results');return
        blindfile=results/'blind_paired_predictions.parquet';receipt=results/'blind_receipt.json'
        seal=sha(results/'freeze.json')
        if not receipt.exists():
            predictions=blind_predict(repo,work,old,helper,folds,protocol,torch.device(a.device))
            helper.write_table(predictions,blindfile)
            helper.seal_json(receipt,{'freeze_sha256':seal,'blind_sha256':sha(blindfile),'n_rows':len(predictions),
                'device':str(a.device),'torch_version':str(torch.__version__),'outer_labels_read_before_prediction':False,
                'archived_comparison_read_before_prediction':False})
        b=read(receipt)
        if sha(blindfile)!=b['blind_sha256'] or seal!=b['freeze_sha256'] or b['n_rows']!=9771:
            raise ValueError('Blind prediction seal changed')
        blind=pd.read_parquet(blindfile)
        if set(blind)!=set(PAIR+COMMON+['gru_native_m','gru_unseen_m']+COEFF):
            raise ValueError('Unexpected blind fields')
        helper.validate_inventory(blind,folds)
        scored,labels=match_and_score(blind,repo,old/'work/results',folds,helper)
        seq,summary=summarize(scored)
        check_replay(seq,summary,old/'work/results')
        for frame,name in [(scored,'scored_windows.parquet'),(seq,'paired_per_sequence.csv'),(summary,'paired_summary.csv')]:
            helper.write_table(frame,results/name)
        names=['freeze.json',receipt.name,blindfile.name,'scored_windows.parquet','paired_summary.csv',
               'paired_per_sequence.csv']
        helper.seal_json(completed,{'file_sha256':{n:sha(results/n) for n in names},'n_checkpoints':15,
            'n_intervals_per_seed':3257,'n_sequences':23,'n_window_seed_pairs':9771,'seeds':list(SEEDS),
            'primary':'mean_of_seed_metrics','secondary':'ensemble','historical_comparator_sha256':ARCHIVE_SHA,
            'native_label_sha256':labels,'reproduced_all_legacy_sequence_and_summary_scores':True,
            'beta':1.,'prior_test_access':True,
            'paired_comparisons':'GRU minus original PPN or CNN in metres; negative RMSE and absolute change contrasts favour GRU.'})
        cols=['estimand']+[m+'_'+v+'_rmse_m' for m in MODELS for v in VIEWS]
        print(summary[cols].to_string(index=False))

if __name__=='__main__':
    main()
