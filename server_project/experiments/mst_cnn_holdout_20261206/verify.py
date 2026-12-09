#!/usr/bin/env python3
"""Replay the ADVIO deterministic-policy holdout from per-window outputs, independently of training/evaluation.

Run after evaluation. --raw-archive points to the original accuracy_upgrade directory
with cache/final_locked, and checks each pressure interval and native label. For a
historical PPN-only preflight, use --archive-only (no access to new predictions or raw labels).
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (260730, 314159, 20260731)
KEY = ['sequence_id', 'window_id', 'seed']
PHYSICAL = ['fold', 'window_start', 'window_end', 'duration', 'start_source_event_index',
            'end_source_event_index', 'events_native', 'events_unseen', 'delta_h_physics', 'reference_m']
SEQ_KEYS = ['estimand', 'sequence_id']
N_WINDOW, N_SEQUENCE = 3257, 23
OLD_RECEIPT_HASH = '3269f6cafc43f53c1624b6367e47bd46d7b7a0bf91c834930aa66b30f3671db2'
DEFAULT_PPN = (Path(__file__).resolve().parents[2] / 'output'
               / 'mst_resubmission_experiments_20261125/server_results/unseen')
OLD_NAMES = {x: 'ppn_' + x for x in ['native_rmse_m', 'unseen_rmse_m', 'delta_rmse_m', 'paired_prediction_mae_m']}
DOWNSTREAM = ('cnn', 'ppn')
STATS = ('native_rmse_m', 'unseen_rmse_m', 'delta_rmse_m', 'paired_prediction_mae_m')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for data in iter(lambda: source.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def close(left, right, message, atol=2e-10):
    np.testing.assert_allclose(np.asarray(left, dtype=float), np.asarray(right, dtype=float),
                               atol=atol, rtol=0, equal_nan=False, err_msg=message)


def nonempty(frame, cols, label):
    missing = set(cols) - set(frame)
    require(not missing, f'{label} missing columns {missing}')
    require(not frame.empty and not frame[cols].isna().any().any(), f'{label} empty or missing values')
    floats = frame[cols].select_dtypes(include=np.number)
    require(np.isfinite(floats.to_numpy(dtype=float)).all(), f'{label} has nonfinite values')


def keyed(frame, fields, label):
    nonempty(frame, KEY + fields, label)
    require(not frame.duplicated(KEY).any(), f'{label} duplicate window/seed')
    return frame.set_index(KEY).sort_index()


def validate_samples(frame):
    count = frame.groupby(level=['sequence_id', 'window_id']).size()
    require(len(count) == N_WINDOW and (count == len(SEEDS)).all(), 'Expected 3257 physical windows at all three seeds')
    require(set(frame.index.get_level_values('seed')) == set(SEEDS), 'Expected archived three seeds')
    require(set(frame.index.get_level_values('sequence_id')) == {f'advio-{i:02}' for i in range(1, 24)},
            'Expected ADVIO-01..23')
    require(set(frame.fold) == set(range(5)) and frame.groupby(level='sequence_id').fold.nunique().eq(1).all(),
            'Each held-out sequence must appear in one of the five folds')
    require(frame.groupby(level=['sequence_id', 'window_id'])[PHYSICAL].nunique().eq(1).all().all(),
            'Physical metadata varies across seeds')
    require((frame.events_native >= frame.events_unseen).all() and (frame.events_unseen >= 2).all(),
            'Invalid per-window event counts')
    close(frame.window_end - frame.window_start, frame.duration, 'Duration/time mismatch')
    close(frame.end_source_event_index - frame.start_source_event_index + 1, frame.events_native,
          'Inconsistent pressure event indices', atol=0)


def align(a, b, message):
    require(a.index.equals(b.index), f'{message}: mismatched keys, IDs, seeds or coverage')


def derive(frame, models):
    """Use one windows-by-seeds prediction matrix per sequence and view; no evaluator imports."""
    rows = []
    for seq_id, block in frame.groupby(level='sequence_id', sort=True):
        sample = block.xs(SEEDS[0], level='seed')
        nwin = len(sample)
        entry = {'sequence_id': seq_id, 'fold': int(sample.fold.iloc[0]), 'n_windows': nwin}
        target = sample.reference_m.to_numpy()[:, None]
        physics = sample.delta_h_physics.to_numpy()[:, None]
        fixed = float(np.sqrt(np.mean((physics - target) ** 2)))
        same = float(np.mean(sample.events_native.to_numpy() == sample.events_unseen.to_numpy()))
        by_est = {name: {**entry, 'estimand': name, 'physics_rmse_m': fixed, 'identical_retention_fraction': same}
                  for name in ('ensemble', 'mean_of_seed_metrics', *(f'seed_{s}' for s in SEEDS))}
        for model in models:
            def matrix(view):
                # Use the seed column labels to enforce identical ordering; unstack sorts physical windows.
                wide = block[f'{model}_{view}_m'].unstack('seed')[list(SEEDS)]
                align(wide, sample, 'Window order differs when reshaping seeds')
                return wide.to_numpy(dtype=np.float64)
            native, held = matrix('native'), matrix('unseen')
            # Last column uses averaged predictions before evaluating each error or absolute change.
            native = np.column_stack([native, native.mean(axis=1)])
            held = np.column_stack([held, held.mean(axis=1)])
            r0, r1 = (np.sqrt(np.mean((v - target)**2, axis=0)) for v in (native, held))
            shift = np.abs(held - native).mean(axis=0)
            for key, v in zip(STATS, [r0, r1, r1-r0, shift]):
                col = f'{model}_{key}'
                for i, seed in enumerate(SEEDS):
                    by_est[f'seed_{seed}'][col] = float(v[i])
                by_est['ensemble'][col] = float(v[-1])
                by_est['mean_of_seed_metrics'][col] = float(v[:-1].mean())
        if set(models) == set(DOWNSTREAM):
            for r in by_est.values():
                for which in STATS:
                    r['cnn_minus_ppn_' + which] = r['cnn_' + which] - r['ppn_' + which]
                for which in ('native_rmse_m', 'unseen_rmse_m'):
                    for model in DOWNSTREAM:
                        r[model + '_minus_physics_' + which] = r[model + '_' + which] - r['physics_rmse_m']
        rows.extend(by_est.values())
    per = pd.DataFrame(rows).sort_values(SEQ_KEYS)
    metrics = [c for c in per if c not in [*SEQ_KEYS, 'fold', 'n_windows']]
    # Draw indices once on lexicographically sorted paired complete sequences, like the frozen PPN analysis.
    indices = np.random.default_rng(1100314).integers(N_SEQUENCE, size=(10000, N_SEQUENCE))
    summary = []
    for est, block in per.groupby('estimand', sort=True):
        record = {'estimand': est, 'n_sequences': len(block), 'n_windows': int(block.n_windows.sum())}
        for c in metrics:
            x = block[c].to_numpy()
            record[c] = float(x.mean())
            record[c + '_ci025'], record[c + '_ci975'] = np.quantile(x[indices].mean(axis=1), [.025, .975])
        summary.append(record)
    return per, pd.DataFrame(summary)


def match_table(got, ref, keys, fields, name):
    nonempty(got, keys + fields, name)
    require(not got.duplicated(keys).any(), f'{name} has repeated keys')
    a, b = (t.set_index(keys).sort_index() for t in (got, ref))
    align(a, b, name)
    for c in fields:
        close(a[c], b[c], f'{name}: {c}')


def archived(ppn):
    complete = ppn/'unseen_complete.json'
    require(digest(complete) == OLD_RECEIPT_HASH, 'Archived PPN receipt differs from original 2026-11-25 artifact')
    files = json.loads(complete.read_text())['file_sha256']
    for f, sha in files.items():
        require(digest(ppn/f) == sha, f'Historical PPN file hash mismatch: {f}')
    old = pd.read_parquet(ppn/'scored_windows.parquet').rename(
        columns={'prediction_native_m':'ppn_native_m', 'prediction_unseen_m':'ppn_unseen_m'})
    old = keyed(old, [*PHYSICAL, 'ppn_native_m', 'ppn_unseen_m', 'beta_inner'], 'PPN')
    validate_samples(old)
    close(old.beta_inner, 1., 'Archived optimal inner gains changed', atol=0)
    per, table = derive(old, ('ppn',))
    for fname, expected, keys in [('paired_per_sequence.csv', per, SEQ_KEYS), ('paired_summary.csv', table, ['estimand'])]:
        # All inner-validation gains were one in this experiment, so both old analyses reproduce unit gain.
        base = pd.read_csv(ppn/fname)
        require(set(base.analysis) == {'unit_gain', 'inner_native_gain'}, 'Unknown archived analysis')
        renamed = {f + suf: new + suf for f,new in OLD_NAMES.items() for suf in ['', '_ci025', '_ci975']}
        for name, group in base.groupby('analysis'):
            group = group.drop(columns='analysis').rename(columns=renamed)
            match_table(group, expected, keys, [x for x in group if x not in keys], fname + '/' + name)
    anchors = {'ensemble': [.3735996624370009, .37856446093531376, .004964798498312905, .0529918355535012],
               'mean_of_seed_metrics': [.37869910248414956, .3857720624508557, .007072959966706188,
                                        .059279248953071496]}
    for label, expected in anchors.items():
        close(table.set_index('estimand').loc[label, ['ppn_'+k for k in STATS]], expected, label)
    close(table.physics_rmse_m, .42193895447512636, 'Archived fixed hypsometric macro RMSE')
    return old, files


def raw_audit(root, old):
    """Reconstruct the retained event counts independently from native timestamps and measured pressures."""
    rows, hashes = [], {}
    for fold in range(5):
        folder = root/'cache/final_locked'/f'fold_{fold}'
        f, lab = (folder/s for s in ['test_features.parquet', 'test_labels.parquet'])
        hashes[f'fold_{fold}'] = {'features': digest(f), 'labels': digest(lab)}
        primary = pd.read_parquet(f, filters=[('sampling_view', '=', 'native'), ('window_kind', '=', 'duration'),
                                             ('requested_duration_s', '=', 16.), ('supported', '=', True)])
        labels = pd.read_parquet(lab, filters=[('sampling_view', '=', 'native')], columns=['window_id', 'delta_h_reference'])
        require(not primary.window_id.duplicated().any() and not labels.window_id.duplicated().any(), 'Duplicate raw IDs')
        primary = primary.merge(labels, how='left', on='window_id', validate='one_to_one')
        for r in primary.itertuples(index=False):
            ts, p = np.asarray(r.event_timestamp_s), np.asarray(r.event_pressure_pa)
            require(len(ts) >= 2 and len(p) == len(ts) and np.all(np.diff(ts) > 0) and np.all(p > 0), 'Invalid raw events')
            bins = np.floor((ts - ts[0])/(1/.75) + 1e-12).astype('int64')
            ends = np.nonzero(np.diff(bins))[0]  # last actual event of every occupied bin except the last
            keep = np.unique(np.r_[0, ends, len(ts)-1])
            close([ts[keep[0]], ts[keep[-1]], p[keep[0]], p[keep[-1]]],
                  [r.window_start, r.window_end, r.p_start, r.p_end], 'Measured endpoints mismatch', atol=0)
            source_id = f'ADVIO|{r.sequence_id}|{r.start_source_event_index}|{r.end_source_event_index}|duration|16'
            require(hashlib.sha256(source_id.encode()).hexdigest()[:24] == r.window_id, 'Unexpected physical window ID')
            physics = 287.05*288.15/9.80665*np.log(p[0]/p[-1])
            close(r.delta_h_physics, physics, 'Hypsometric conversion from raw endpoint pressures')
            rows.append(dict(sequence_id=r.sequence_id, window_id=r.window_id, fold=fold,
                             start_source_event_index=r.start_source_event_index, end_source_event_index=r.end_source_event_index,
                             events_native=len(ts), events_unseen=len(keep), window_start=ts[0], window_end=ts[-1],
                             duration=ts[-1]-ts[0], delta_h_physics=physics, reference_m=r.delta_h_reference))
    raw = pd.DataFrame(rows).set_index(KEY[:-1]).sort_index()
    ref = old.xs(SEEDS[0], level='seed')
    align(raw, ref, 'Archived scored rows vs source window files')
    for c in PHYSICAL:
        close(raw[c], ref[c], 'Raw replay '+c)
    return {'n_source_windows':len(raw), 'n_changed_event_subsets':int((raw.events_native != raw.events_unseen).sum()),
            'original_files_sha256':hashes}


def validate_new(results, old):
    names = ['scored_windows.parquet', 'blind_paired_predictions.parquet', 'paired_per_sequence.csv',
             'paired_summary.csv', 'freeze.json', 'blind_receipt.json', 'complete.json']
    files = {f:digest(results/f) for f in names}
    complete = json.loads((results/'complete.json').read_text())
    require(complete['file_sha256'] == {f:h for f,h in files.items() if f != 'complete.json'},
            'New evaluation files differ from completion receipt')
    require(complete['n_outer_sequences'] == N_SEQUENCE and complete['n_intervals_per_seed'] == N_WINDOW and
            complete['n_checkpoints'] == 15 and set(complete['seeds']) == set(SEEDS) and
            complete['primary'] == 'mean_of_seed_metrics' and complete['secondary'] == 'ensemble' and
            complete['perfloc_loaded'] is False, 'Unexpected evaluation completion record')
    require(complete['ppn_scored_sha256'] == 'e31ef621e64556d16ab231281e9b61509bf157994a91c32ec5019e8a100268e0',
            'New evaluation references different comparison file')
    seal = json.loads((results/'blind_receipt.json').read_text())
    require(seal['blind_sha256'] == files['blind_paired_predictions.parquet'] and
            seal['freeze_sha256'] == files['freeze.json'] and seal['n_rows'] == N_WINDOW*len(SEEDS) and
            seal['outer_labels_read_before_prediction'] is False and seal['archived_comparison_read_before_prediction'] is False,
            'Blind prediction receipt/hash mismatch')
    freeze = json.loads((results/'freeze.json').read_text())
    require(freeze['gain'] == 1 and freeze['duration_s'] == 16 and freeze['held_view'] == 'causal_0p75hz' and
            freeze['bootstrap']['draws'] == 10000 and freeze['bootstrap']['seed'] == 1100314 and
            set(freeze['training_views']) == {'native','causal_0p5hz','causal_0p25hz','random_thinning'} and
            set(freeze['scalar_normalizer_views']) == {'native','causal_0p5hz','causal_0p25hz'},
            'Model/evaluation freeze settings mismatch')
    runs = [(f['fold'],r['seed'],r['checkpoint_sha256']) for f in freeze['folds'] for r in f['runs']]
    require(len(runs) == 15 and len({h for _,_,h in runs}) == 15 and
            {(n,s) for n,s,_ in runs} == {(n,s) for n in range(5) for s in SEEDS}, 'Incomplete frozen model inventory')
    for fold in freeze['folds']:
        observed = set(old.loc[old.fold.eq(fold['fold'])].index.get_level_values('sequence_id'))
        require(observed == set(fold['test_groups']), 'Frozen outer sequences differ from PPN scoring')
    got = keyed(pd.read_parquet(results/names[0]), PHYSICAL + [f'{m}_{v}_m' for m in DOWNSTREAM for v in ('native','unseen')],
                'CNN+PPN')
    validate_samples(got)
    align(got, old, 'New vs archived physical-window and seed keys')
    for c in PHYSICAL + ['ppn_native_m', 'ppn_unseen_m']:
        close(got[c], old[c], 'New vs archived PPN '+c)
    raw_blind = pd.read_parquet(results/names[1])
    require(not {'reference_m','delta_h_reference','residual_target','ppn_native_m','ppn_unseen_m'} & set(raw_blind), 'Reference label present in blind output')
    blind_cols = ['cnn_native_m','cnn_unseen_m',*PHYSICAL[:-1]]
    blind = keyed(raw_blind, blind_cols, 'blind CNN')
    align(blind, got, 'New blind vs scored keys')
    for c in blind_cols:
        close(blind[c], got[c], 'Blind vs scored '+c, atol=0)
    per, summary = derive(got, DOWNSTREAM)
    for name, expected, keys in [('paired_per_sequence.csv', per, SEQ_KEYS), ('paired_summary.csv', summary, ['estimand'])]:
        table = pd.read_csv(results/name)
        fields = [c for c in expected if c not in keys]
        require(set(table) == set(expected), f'{name} contains unexpected or omitted fields: {set(table) ^ set(expected)}')
        match_table(table, expected, keys, fields, 'New '+name)
    return {
        'source_files_sha256': files,
        'replayed_metrics': summary.query("estimand in ['mean_of_seed_metrics','ensemble']").to_dict('records'),
        'paired_complete_sequence_counts': [
            {'estimand':name, **{c: int((block[c] < 0).sum()) for c in
                                ['cnn_minus_ppn_native_rmse_m','cnn_minus_ppn_unseen_rmse_m',
                                 'cnn_minus_ppn_delta_rmse_m','cnn_minus_ppn_paired_prediction_mae_m']}}
            for name,block in per.groupby('estimand') if name in ('mean_of_seed_metrics','ensemble')],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ppn', type=Path, default=DEFAULT_PPN, help='archived PPN unseen directory')
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--results', type=Path, help='new CNN evaluation results directory')
    modes.add_argument('--archive-only', action='store_true', help='preflight archived PPN artifacts alone')
    parser.add_argument('--raw-archive', type=Path, help='original accuracy_upgrade directory (post-freeze only)')
    parser.add_argument('--receipt', type=Path, help='save atomic JSON verification receipt')
    args = parser.parse_args()
    if args.archive_only and args.raw_archive:
        parser.error('--raw-archive is a post-freeze check and requires --results')
    old, files = archived(args.ppn)
    receipt = {'status':'verified', 'scope':'archived_ppn_only' if args.archive_only else 'new_cnn_vs_archived_ppn',
               'n_windows':N_WINDOW, 'n_sequences':N_SEQUENCE, 'n_window_seed_pairs':len(old),
               'folds':5, 'seeds':SEEDS, 'bootstrap':{'unit':'complete paired sequence', 'replicates':10000, 'seed':1100314},
               'original_ppn_file_sha256':files, 'raw_source_replay':None}
    if args.results:
        receipt.update(validate_new(args.results, old))
        if args.raw_archive:
            receipt['raw_source_replay'] = raw_audit(args.raw_archive, old)
    receipt['verified_at_utc'] = datetime.now(timezone.utc).isoformat()
    receipt['verifier_sha256'] = digest(Path(__file__))
    if args.receipt:
        temp = args.receipt.with_name('.'+args.receipt.name+'.tmp')
        temp.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
        os.replace(temp, args.receipt)
    print(json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
