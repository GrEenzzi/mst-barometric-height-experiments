#!/usr/bin/env python3
"""Fit one independent leave-0.75-Hz-out fold/seed in an isolated workspace."""
import argparse
import fcntl
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

SEEDS = (260730, 20260731, 314159)
SEEN = ('native', 'causal_0p5hz', 'causal_0p25hz')
TRAIN = (*SEEN, 'random_thinning')
UNSEEN = 'causal_0p75hz'


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def safe_roots(archive, output):
    archive, output = archive.resolve(), output.resolve()
    if archive == output or archive in output.parents or output in archive.parents:
        raise ValueError('Choose a separate output directory outside the frozen archive.')
    return archive, output


def prepare_fold(archive, output, n_fold, fold):
    import common
    import window_data as wd
    cache = output / 'cache'
    dest = cache / 'dev' / f'fold_{n_fold}'
    dest.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(cache / 'prepare.lock'):
        sensors = cache / 'sensors'
        if not sensors.exists():
            sensors.symlink_to((archive / 'cache/sensors').resolve(), target_is_directory=True)
        if sensors.resolve() != (archive / 'cache/sensors').resolve():
            raise ValueError('Input sensor archive differs from the prepared workspace')
    with exclusive(dest.parent / f'fold_{n_fold}.lock'):
        if dest.exists():
            audit = json.loads((dest / 'prepare.json').read_text())
            if audit['archive'] != str(archive) or tuple(audit['stored_views']) != SEEN or audit['normalizer_sha256'] != common.sha256_file(dest / 'training_normalizer.json'):
                raise RuntimeError('Existing cache failed provenance checks')
            return
        temp = Path(tempfile.mkdtemp(prefix=dest.name + '-', dir=dest.parent))
        try:
            info = {'archive': str(archive), 'stored_views': SEEN, 'augmentation': TRAIN, 'fold': fold['fold_id']}
            for role, groups in [('train', fold['train_groups']), ('validation', fold['validation_groups'])]:
                # Predicate pushdown also excludes the held-out condition from feature lookup.
                filters = [('sampling_view', 'in', list(SEEN)), ('sequence_id', 'in', groups), ('window_kind', '=', 'duration')]
                role_file = archive / 'cache/dev' / dest.name / f'{role}_windows.parquet'
                frame = pd.read_parquet(role_file, filters=filters)
                if set(frame.sequence_id) != set(groups) or set(frame.sampling_view) != set(SEEN):
                    raise ValueError(f'{role}: incomplete view/sequence coverage')
                keys = ['sequence_id', 'window_id', 'sampling_view']
                if frame.duplicated(keys).any() or not frame.groupby(['sequence_id','window_id']).size().eq(3).all():
                    raise ValueError(f'{role}: duplicate or unmatched physical windows')
                lookup = pd.read_parquet(archive / 'cache/dev/deployment_feature_lookup.parquet', filters=filters[:2])
                frame = wd.attach_feature_lookup(frame, lookup)
                frame.to_parquet(temp / role_file.name, index=False)
                info[role] = {'groups': groups, 'view_rows': frame.sampling_view.value_counts().to_dict()}
                if role == 'train':
                    norm = wd.fit_window_normalizer(frame, wd.SensorStore(sensors), train_groups=groups)
                    norm.save(temp / 'training_normalizer.json')
                    info['normalizer_sha256'] = common.sha256_file(temp / 'training_normalizer.json')
                    info['normalizer_fit_rows'] = norm.fit_window_count
            write_json(temp/'prepare.json', info)
            temp.rename(dest)
        finally:
            if temp.exists(): shutil.rmtree(temp)


def job_path(output, fold_id, seed):
    return output / 'checkpoints/focused_full/ppn_affine' / fold_id / f'seed_{seed}' / 'L0'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--fold', required=True, type=int, choices=range(5))
    p.add_argument('--seed', required=True, type=int, choices=SEEDS)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    archive, output = safe_roots(args.archive, args.output)
    sys.path.insert(0, str(archive / 'scripts'))
    import common
    import train_window as fitter
    config = common.load_config(archive / 'configs/base.yaml')
    if set(config['train_views']) != set((*TRAIN, UNSEEN)) or tuple(config['seeds']) != SEEDS:
        raise ValueError('Unexpected base protocol')
    config['train_views'] = list(TRAIN)
    folds = common.load_folds(config); fold = folds[args.fold]
    prepare_fold(archive, output, args.fold, fold)
    run = job_path(output, fold['fold_id'], args.seed)
    with exclusive(output / 'job_locks' / f'f{args.fold}_s{args.seed}.lock'):
        completion = run / 'unseen_train_complete.json'
        if completion.is_file():
            if common.sha256_file(run/'best_checkpoint.pt') != json.loads(completion.read_text())['checkpoint_sha256']:
                raise ValueError('A completed checkpoint was modified')
            return
        if (output / 'unseen_freeze.json').exists():
            raise RuntimeError('Run already frozen; cannot replace checkpoints')
        # Interrupted jobs may be rerun; keep the old partial checkpoint directory for inspection.
        if run.exists():
            run.rename(run.with_name('incomplete-' + str(os.getpid()) + '-' + str(__import__('time').time_ns())))
        fitter.EXPERIMENT_ROOT = output
        fitter.load_config = lambda: config
        # Record the source file identity independently of a git checkout on a compute node.
        source_sha = common.sha256_file(archive/'scripts/train_window.py')
        try: common.git_commit()
        except Exception: fitter.git_commit = lambda: 'source-sha256:' + source_sha
        sys.argv = ['train_window.py', '--stage', 'focused_full', '--fold', str(args.fold), '--seed', str(args.seed), '--model', 'ppn_affine', '--loss-set', 'L0', '--low-memory', '--device', args.device]
        if fitter.main() != 0: raise RuntimeError('Frozen trainer did not finish')
        summary = json.loads((run / 'run_summary.json').read_text())
        prep_path = output/'cache/dev'/f'fold_{args.fold}'/'prepare.json'
        write_json(completion, {'fold': args.fold, 'seed': args.seed, 'training_views': TRAIN, 'normalizer_views': SEEN, 'checkpoint_selection_view': 'native', 'outer_test_access': False, 'perfloc_access': False, 'trainer_sha256': source_sha, 'config_source_sha256': common.sha256_file(archive/'configs/base.yaml'), 'split_sha256': config['frozen_split_sha256'], 'prepare_sha256': common.sha256_file(prep_path), 'normalizer_sha256': json.loads(prep_path.read_text())['normalizer_sha256'], 'checkpoint_sha256': summary['checkpoint_sha256'], 'validation_prediction_sha256': summary['validation_prediction_sha256']})


if __name__ == '__main__':
    main()
