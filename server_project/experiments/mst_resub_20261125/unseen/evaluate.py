#!/usr/bin/env python3
"""Freeze 15 unseen-policy fits, predict blind ADVIO windows, and score pairs."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train import SEEDS, TRAIN, SEEN, UNSEEN, exclusive, job_path, safe_roots, write_json

KEY = ['sequence_id', 'window_id']
BETAS = (0.25, 0.50, 0.75, 1.0)
PHYS = 'physics_prediction_m'
REF = 'reference_m'


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def unique_pairs(frame):
    if frame.empty or frame.duplicated(KEY).any():
        raise ValueError('Empty or duplicate physical-window set')
    return frame.set_index(KEY).sort_index()


def validate_freeze_record(run, prepare, fold_number, seed):
    from common import sha256_file
    record = json.loads((run/'unseen_train_complete.json').read_text())
    if (record['fold'] != fold_number or record['seed'] != seed or tuple(record['training_views']) != TRAIN
        or tuple(record['normalizer_views']) != SEEN or record['checkpoint_selection_view'] != 'native'
        or record['outer_test_access'] or record['perfloc_access']):
        raise ValueError(f'Invalid training protocol: {run}')
    for artifact, field in [(run/'best_checkpoint.pt','checkpoint_sha256'), (run/'validation_predictions.parquet','validation_prediction_sha256'), (prepare/'training_normalizer.json','normalizer_sha256'), (prepare/'prepare.json','prepare_sha256')]:
        if sha256_file(artifact) != record[field]:
            raise ValueError(f'Training artifact changed: {artifact}')
    return record


def freeze(output, folds):
    from common import sha256_file
    ports = []
    for number, fold in enumerate(folds):
        preds, records = [], []
        prep = output/'cache/dev'/f'fold_{number}'
        for seed in SEEDS:
            run = job_path(output, fold['fold_id'], seed)
            records.append(validate_freeze_record(run, prep, number, seed))
            val = pd.read_parquet(run/'validation_predictions.parquet', filters=[('requested_duration_s','=',16.), ('sampling_view','=','native')])
            if set(val.sequence_id) != set(fold['validation_groups']):
                raise ValueError('Unexpected native validation sequences')
            val = unique_pairs(val)
            if preds:
                pd.testing.assert_frame_equal(val[[PHYS,REF]], preds[0][[PHYS,REF]])
            preds.append(val)
        base = preds[0][PHYS]
        ref = preds[0][REF]
        residual = pd.concat([x['prediction_m']-base for x in preds],axis=1).mean(axis=1)
        scores = [(float((base + b*residual - ref).groupby(level='sequence_id').agg(rmse).mean()), b) for b in BETAS]
        _, best = min(scores)  # ties use smaller beta
        ports.append({'fold': number, 'training': records, 'sensitivity_beta': best, 'native_validation_sequence_macro_rmse_by_beta': {str(b): v for v,b in scores}})
    protocol = {'holdout': UNSEEN, 'primary_duration_s':16, 'primary_beta':1., 'sensitivity_rule':'single gain per fold: lowest equally weighted native 16-s inner-validation sequence RMSE of 3-seed ensemble, then smaller beta', 'sampling_rule':'window-relative last observation per elapsed-time bin, both native endpoints retained', 'bootstrap':{'unit':'complete sequence','draws':10000,'seed':1100314}, 'folders':ports, 'evaluator_sha256':sha256_file(Path(__file__)), 'trainer_wrapper_sha256':sha256_file(Path(__file__).with_name('train.py'))}
    path=output/'unseen_freeze.json'
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError('Attempted change after freeze; use a new run directory')
    else:
        write_json(path, protocol)
    return protocol


def make_inputs(native, sensors):
    from window_data import causal_view_indices, raw_features, SensorStore
    store = SensorStore(sensors)
    native = unique_pairs(native).reset_index()
    meta = native[KEY+['window_start','window_end','start_source_event_index','end_source_event_index','duration','delta_h_physics']].copy()
    matrices = {'native': [], UNSEEN: []}
    counts = []
    for row in native.to_dict('records'):
        ts = np.asarray(row['event_timestamp_s']); keep = causal_view_indices(ts, 0.75)
        if keep[0] != 0 or keep[-1] != len(ts)-1 or not np.all(np.diff(keep)>0):
            raise ValueError('Held-out policy did not preserve ordered native endpoints')
        if float(row['target_rate_hz']) != -1: raise ValueError('Invalid native descriptor')
        for key in ['event_feature_values','scalar_feature_values']:
            row.pop(key, None)
        raw, _ = raw_features(row,store)
        matrices['native'].append(raw)
        held = dict(row, target_rate_hz=0.75, sampling_view=UNSEEN)
        raw_held,_ = raw_features(held, store, selected=keep)
        if raw[15] != -1 or raw_held[15] != np.float32(.75): raise ValueError('Wrong policy input')
        matrices[UNSEEN].append(raw_held)
        counts.append((len(ts),len(keep)))
    meta[['events_native','events_unseen']] = np.array(counts)
    return meta, {v: np.stack(rows) for v,rows in matrices.items()}


@torch.inference_mode()
def predict_fold(archive, output, device, fold, settings, base_config):
    from common import sha256_file
    from models import build_model
    from window_data import SCALAR_FEATURE_NAMES, EVENT_FEATURE_NAMES, WindowNormalizer
    number=settings['fold']
    folder=archive/'cache/final_locked'/f'fold_{number}'
    native=pd.read_parquet(folder/'test_features.parquet',filters=[('sampling_view','=','native'),('window_kind','=','duration'),('requested_duration_s','=',16.),('supported','=',True)])
    if set(native.sequence_id)!=set(fold['test_groups']) or {'delta_h_reference','residual_target'} & set(native):
        raise ValueError('Invalid outer-test feature-only input')
    meta,matrices=make_inputs(native,archive/'cache/sensors')
    result=[]
    prep=output/'cache/dev'/f'fold_{number}'
    norm=WindowNormalizer.load(prep/'training_normalizer.json')
    if set(norm.train_groups)!=set(fold['train_groups']): raise ValueError('Normalizer role mismatch')
    for run in settings['training']:
        seed=run['seed']; root=job_path(output,fold['fold_id'],seed)
        ckpt_path=root/'best_checkpoint.pt'
        if sha256_file(ckpt_path)!=run['checkpoint_sha256'] or sha256_file(prep/'training_normalizer.json')!=run['normalizer_sha256']:
            raise ValueError('Model state changed after freezing')
        ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
        if ckpt['normalizer']['state_hash']!=norm.state_hash: raise ValueError('Wrong checkpoint normalizer')
        spec=base_config['models']['ppn_affine']
        model=build_model(spec,scalar_dim=len(SCALAR_FEATURE_NAMES),event_dim=len(EVENT_FEATURE_NAMES),bound_m=ckpt['provenance']['source_training_bound_m'],ppn_config=base_config['ppn']).to(device).eval()
        model.load_state_dict(ckpt['model_state'])
        out=meta.copy();out['fold']=number;out['seed']=seed;out['beta_inner']=settings['sensitivity_beta']
        for view,col in [('native','native'),(UNSEEN,'unseen')]:
            normed=norm.scalar(matrices[view]); preds=[]
            for i in range(0,len(meta),512):
                sl=slice(i,i+512)
                def tensor(x): return torch.tensor(x,dtype=torch.float32,device=device)
                # Frozen PhysicsParameterModel uses the scalar, physics and duration inputs only.
                result_batch=model(tensor(normed[sl]),None,None,tensor(meta.delta_h_physics.to_numpy()[sl]),tensor(meta.duration.to_numpy()[sl]))
                preds.extend(result_batch.prediction.cpu().tolist())
            out[f'prediction_{col}_m']=preds
        if not np.isfinite(out.select_dtypes('number')).all().all(): raise ValueError('Non-finite prediction')
        result.append(out)
    return pd.concat(result,ignore_index=True)


def summarize(frame, mode):
    # Each mode aggregates the same paired 16-s physical windows separately.
    rows=[]
    for seq,g in frame.groupby('sequence_id',sort=True):
        reference=g[REF].to_numpy(); phys=g['delta_h_physics'].to_numpy()
        gain=1. if mode=='unit_gain' else g['beta_inner'].to_numpy()
        native=phys+gain*(g['prediction_native_m'].to_numpy()-phys)
        held=phys+gain*(g['prediction_unseen_m'].to_numpy()-phys)
        r0=rmse(native-reference); r1=rmse(held-reference)
        rows.append({'sequence_id':seq,'fold':int(g.fold.iloc[0]),'analysis':mode,'n_windows':len(g),'physics_rmse_m':rmse(phys-reference),'native_rmse_m':r0,'unseen_rmse_m':r1,'delta_rmse_m':r1-r0,'paired_prediction_mae_m':np.abs(held-native).mean(),'identical_retention_fraction':(g.events_native==g.events_unseen).mean()})
    return pd.DataFrame(rows)


def score(archive, output, predictions, folds, protocol):
    labels=[]
    for n,_ in enumerate(folds):
        label=pd.read_parquet(archive/'cache/final_locked'/f'fold_{n}'/'test_labels.parquet',filters=[('sampling_view','=','native')],columns=['window_id','delta_h_reference'])
        keys=predictions.loc[predictions.fold.eq(n), KEY].drop_duplicates()
        label=keys.merge(label,on='window_id',how='left',validate='one_to_one')
        label['fold']=n;labels.append(label)
    scored=predictions.merge(pd.concat(labels),on=['fold',*KEY],how='left',validate='many_to_one').rename(columns={'delta_h_reference':REF})
    if scored[REF].isna().any() or scored.duplicated(['fold',*KEY,'seed']).any(): raise ValueError('Invalid paired labels')
    grouping=['fold',*KEY]
    grouped=scored.groupby(grouping)
    if not grouped.size().eq(3).all() or not grouped.seed.nunique().eq(3).all(): raise ValueError('Incomplete seed coverage')
    invariants=['delta_h_physics',REF,'beta_inner','events_native','events_unseen','window_start','window_end','start_source_event_index','end_source_event_index','duration']
    if grouped[invariants].nunique().ne(1).any().any(): raise ValueError('Inputs disagree between seeds')
    ens=grouped.agg({**{k:'first' for k in invariants},'prediction_native_m':'mean','prediction_unseen_m':'mean'}).reset_index()
    expected={seq for f in folds for seq in f['test_groups']}
    if ens.sequence_id.nunique()!=23 or set(ens.sequence_id)!=expected or ens.groupby('sequence_id').fold.nunique().max()!=1: raise ValueError('Outer sequence coverage mismatch')
    # Write machine-readable evidence only after all predictions are frozen.
    scored.to_parquet(output/'scored_windows.parquet',index=False)
    seq_rows = []
    summaries = []
    for mode in ('unit_gain', 'inner_native_gain'):
        ensemble_seq = summarize(ens, mode)
        ensemble_seq['estimand'] = 'ensemble'
        seed_tables = []
        for seed in SEEDS:
            result = summarize(scored.loc[scored.seed.eq(seed)], mode)
            result['estimand'] = f'seed_{seed}'
            seed_tables.append(result)
        per_seed = pd.concat(seed_tables, ignore_index=True)
        # The manuscript's local estimator averages the three seed-specific RMSEs
        # within each sequence. Figure 4 instead averages predictions before RMSE.
        keys = ['sequence_id', 'fold', 'analysis', 'n_windows']
        metrics = ['physics_rmse_m', 'native_rmse_m', 'unseen_rmse_m', 'delta_rmse_m',
                   'paired_prediction_mae_m', 'identical_retention_fraction']
        by_sequence = per_seed.groupby(keys, as_index=False, sort=True)[metrics].mean()
        if len(by_sequence) != 23:
            raise ValueError('Incomplete complete-sequence pairs across seeds')
        by_sequence['estimand'] = 'mean_of_seed_metrics'
        for seq in [ensemble_seq, by_sequence, *seed_tables]:
            name = str(seq.estimand.iloc[0])
            seq_rows.append(seq)
            entry = {'estimand': name, 'analysis': mode, 'n_sequences': len(seq),
                     'n_windows': int(seq.n_windows.sum())}
            stat = protocol['bootstrap']
            indexes = np.random.default_rng(stat['seed']).integers(len(seq), size=(stat['draws'],len(seq)))
            for metric in metrics:
                values = seq[metric].to_numpy()
                entry[metric] = values.mean()
                if metric in ('delta_rmse_m','paired_prediction_mae_m'):
                    entry[metric+'_ci025'], entry[metric+'_ci975'] = np.quantile(values[indexes].mean(axis=1), [.025,.975])
            summaries.append(entry)
    return pd.concat(seq_rows,ignore_index=True),pd.DataFrame(summaries)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--device',default='cpu');p.add_argument('--freeze-only',action='store_true')
    args=p.parse_args();archive,output=safe_roots(args.archive,args.output)
    sys.path.insert(0,str(archive/'scripts'));import common
    base=common.load_config(archive/'configs/base.yaml');folds=common.load_folds(base)
    with exclusive(output/'evaluate.lock'):
        protocol=freeze(output,folds)
        if args.freeze_only:return
        product=output/'unseen_complete.json'
        if product.exists():
            saved=json.loads(product.read_text());files=saved['file_sha256']
            if any(common.sha256_file(output/n)!=h for n,h in files.items()): raise ValueError('Completed outputs were altered')
            return
        predfile=output/'blind_paired_predictions.parquet'
        parts=[predict_fold(archive,output,args.device,fold,settings,base) for fold,settings in zip(folds,protocol['folders'])]
        blind=pd.concat(parts,ignore_index=True)
        blind.to_parquet(predfile.with_suffix('.tmp'),index=False);os.replace(predfile.with_suffix('.tmp'),predfile)
        blind_hash=common.sha256_file(predfile)
        # No outer labels were opened until all fold/seed predictions were written to disk.
        seq,summary=score(archive,output,blind,folds,protocol)
        seq.to_csv(output/'paired_per_sequence.csv',index=False);summary.to_csv(output/'paired_summary.csv',index=False)
        products=['unseen_freeze.json','paired_per_sequence.csv','paired_summary.csv','scored_windows.parquet']
        write_json(product,{'file_sha256':{**{f:common.sha256_file(output/f) for f in products},predfile.name:blind_hash},'perfloc_loaded':False,'independent_unit':'complete ADVIO sequence','n_outer_sequences':23,'n_checkpoints':15,'primary':'ensemble / unit_gain / 16s','local_manuscript_estimand':'mean_of_seed_metrics / unit_gain / 16s','prediction_consistency_unit':'metres, mean absolute paired same-window height difference within complete sequence; equal weight across sequences'})
        print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
