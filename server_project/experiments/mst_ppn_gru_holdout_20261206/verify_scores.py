"""Verify raw interval identities, the affine equation and all model contrasts without using the evaluation module."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def same(observed, expected, description, tolerance=1e-10):
    np.testing.assert_allclose(observed, expected, rtol=0, atol=tolerance, equal_nan=False, err_msg=description)


def data_check(result_dir, archive):
    hashes = read_json(result_dir / 'complete.json')['file_sha256']
    for filename, expected in hashes.items():
        if sha256(result_dir / filename) != expected:
            raise ValueError(f'{filename} changed after scoring')
    if sha256(archive) != 'a38af108e850184f7e42fa581d544c6d14f32db3c6976594c3e3a51606254ff7':
        raise ValueError('Wrong archived reference predictions')
    columns = ['sequence_id', 'fold', 'window_id', 'seed']
    new = pd.read_parquet(result_dir / 'scored_windows.parquet').set_index(columns).sort_index()
    old = pd.read_parquet(archive).set_index(columns).sort_index()
    blind = pd.read_parquet(result_dir / 'blind_paired_predictions.parquet').set_index(columns).sort_index()
    assert len(new) == 9771 and new.index.is_unique and new.index.equals(old.index) and new.index.equals(blind.index)
    assert 'reference_m' not in blind and not {'cnn_native_m','ppn_unseen_m'}.intersection(blind)
    for col in old:
        same(new[col], old[col], col, 0.0)
    for col in blind:
        same(new[col], blind[col], col, 0.0)
    diffs = []
    for view in ['native', 'unseen']:
        scale = new[f'gru_{view}_scale_delta'].to_numpy(np.float64)
        rate = new[f'gru_{view}_drift_rate_mps'].to_numpy(np.float64)
        assert np.abs(scale).max() <= 0.15 + 1e-7 and np.abs(rate).max() <= 0.05 + 1e-7
        rebuilt = (1.0 + scale) * new.delta_h_physics.to_numpy(np.float64) + rate * new.duration.to_numpy(np.float64)
        diff = np.abs(rebuilt - new[f'gru_{view}_m'].to_numpy(np.float64))
        assert diff.max() < 5e-6
        diffs.append(float(diff.max()))
    return new.reset_index(), diffs


def independent_metrics(df):
    seeds = (260730, 20260731, 314159)
    methods = ('gru', 'ppn', 'cnn')
    outputs = []
    for (seq, fold), rows in df.groupby(['sequence_id','fold']):
        def matrix(col):
            return rows.pivot(index='window_id', columns='seed', values=col)[list(seeds)].to_numpy(np.float64)
        ref = matrix('reference_m')
        sensors = {col: matrix(col) for col in ['delta_h_physics','events_native','events_unseen']}
        predicted = {m: [matrix(f'{m}_{view}_m') for view in ['native','unseen']] for m in methods}
        assert np.all(ref == ref[:, [0]]) and np.isfinite(ref).all()
        for name, transform in [('mean_of_seed_metrics', lambda x: x), ('ensemble', lambda x: x.mean(1,keepdims=True)),
                                *[(f'seed_{s}', lambda x, i=i: x[:, [i]]) for i,s in enumerate(seeds)]]:
            label = transform(ref)
            def rmse(x):
                err = transform(x)-label
                return float(np.sqrt(np.einsum('ij,ij->j',err,err) / len(err)).mean())
            rec = {'sequence_id':seq,'fold':int(fold),'estimand':name,'n_windows':len(ref)}
            rec['physics_rmse_m'] = rmse(sensors['delta_h_physics'])
            rec['identical_retention_fraction'] = float(np.mean(sensors['events_native'] == sensors['events_unseen']))
            for m, (x,y) in predicted.items():
                rec[f'{m}_native_rmse_m'], rec[f'{m}_unseen_rmse_m'] = rmse(x), rmse(y)
                rec[f'{m}_delta_rmse_m'] = rmse(y) - rmse(x)
                rec[f'{m}_paired_prediction_mae_m'] = np.abs(transform(x)-transform(y)).mean()
                for v in ['native', 'unseen']:
                    rec[f'{m}_minus_physics_{v}_rmse_m'] = rec[f'{m}_{v}_rmse_m'] - rec['physics_rmse_m']
            for m,c in [('gru','ppn'),('gru','cnn'),('cnn','ppn')]:
                for metric in ['native_rmse_m','unseen_rmse_m','delta_rmse_m','paired_prediction_mae_m']:
                    rec[f'{m}_minus_{c}_{metric}'] = rec[f'{m}_{metric}']-rec[f'{c}_{metric}']
            outputs.append(rec)
    return pd.DataFrame(outputs)


def verify_tables(derived, root):
    idx = ['sequence_id','estimand']
    src = pd.read_csv(root/'paired_per_sequence.csv').set_index(idx).sort_index()
    calc = derived.set_index(idx).sort_index()
    assert src.index.equals(calc.index) and set(src)==set(calc)
    same(src, calc[src.columns], 'paired sequence values')
    aggregate = pd.read_csv(root/'paired_summary.csv').set_index('estimand')
    draws = np.random.default_rng(1100314).integers(23,size=(10000,23))
    codes = set(derived) - {'sequence_id','fold','estimand','n_windows'}
    for name, rows in derived.groupby('estimand'):
        assert len(rows)==23 and rows.n_windows.sum()==3257
        rec = aggregate.loc[name]
        for key in codes:
            x = rows.sort_values('sequence_id')[key].to_numpy()
            quantiles=np.percentile(np.mean(x[draws],axis=1),[2.5,97.5])
            same([x.mean(),*quantiles],[rec[key],rec[key+'_ci025'],rec[key+'_ci975']],key)
            if '_minus_' in key:
                assert int((x<0).sum())==rec[key+'_n_lower'] and int((x==0).sum())==rec[key+'_n_tied']
    return len(codes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('receipt',type=Path)
    args = parser.parse_args()
    scores, maxerr = data_check(args.results, args.archive)
    derived = independent_metrics(scores)
    n_metrics = verify_tables(derived,args.results)
    record = dict(verified=True, independent_script_sha256=sha256(Path(__file__)), legacy_forecasts_sha256=sha256(args.archive),
                unique_windows=scores.window_id.nunique(), no_of_sequences=scores.sequence_id.nunique(), model_fits=15,
                forecasts=len(scores)*2, number_of_sequence_metrics=n_metrics, aggregation_orders_and_seeds=5,
                bootstrap_unit='complete sequence', bootstrap_replicates=10000, bootstrap_seed=1100314,
                affine_max_abs_difference_m=maxerr, scale_and_drift_bounds_passed=True)
    args.receipt.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))
if __name__=='__main__':
    main()
