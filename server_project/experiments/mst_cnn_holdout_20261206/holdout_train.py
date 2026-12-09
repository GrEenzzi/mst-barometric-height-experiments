#!/usr/bin/env python3
"""Prepare allowed training inputs and fit an enhanced CNN with deterministic 0.75 Hz held out."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

SEEDS = (260730, 20260731, 314159)
SEEN = ("native", "causal_0p5hz", "causal_0p25hz")
TRAIN = (*SEEN, "random_thinning")
UNSEEN = "causal_0p75hz"
HERE = Path(__file__).resolve().parent
FAIR_SHA = "4be38fb62a7f09d687421b2ef2a5099e65605599d98f4cb2967ab4583a19b140"
PPN_SHA = (
    "fc2a423534a58a0c44490dc6932c49322cb8d472da132afc048a9984a937cf85",
    "eed557fc9d383474c0117c768f6e7130eea1d649a4ce5a39affb4ff5974e5bfe",
    "1c0b8fc6e732fbcd469ce456a80f6b87df3653efa40e1de802ac42b7b5a990b1",
    "95fee2ab24581b91d4cb8df1d957e6289c434473d261993eca0228269f61b7bd",
    "783d1a4eec9da7a79426fbcbc11ed4fc9f21e24bd729323d23145cd90e19f297",
)


def configure(repo, cnn_root=None, fair_root=None):
    repo = Path(repo).resolve()
    cnn = Path(cnn_root or repo / "experiments/tian2026_cnn_bilstm_cross_dataset").resolve()
    parent = repo / "experiments/mst_resub_20261125/cnn"
    default_fair = parent if parent.is_dir() else HERE.parent / "mst_resub_20261125/cnn"
    path = Path(fair_root or default_fair).resolve() / "fair_cnn.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FAIR_SHA:
        raise RuntimeError(f"Unexpected archived enhanced-CNN source at {path}")
    os.environ["TIAN2026_UPSTREAM_ROOT"] = str(repo)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    sys.path.insert(0, str(cnn / "src"))
    spec = importlib.util.spec_from_file_location("archived_fair_cnn", path)
    fair = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fair)
    fair.get_folds(repo)
    return fair, cnn


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def read_json(path):
    return json.loads(path.read_text())


def check_norm(fair, directory, fold, split):
    audit = read_json(directory / "prepare.json")
    norm = read_json(directory / "training_normalizer.json")
    if not (fair.digest(directory / "training_normalizer.json") == audit["normalizer_sha256"] == PPN_SHA[fold]
            and tuple(audit["stored_views"]) == SEEN and tuple(audit["augmentation"]) == TRAIN
            and audit["fold"] == split["fold_id"] and set(norm["train_groups"]) == set(split["train_groups"])
            and len(norm["scalar_feature_names"]) == 34
            and audit["normalizer_fit_rows"] == norm["fit_window_count"]):
        raise ValueError(f"Invalid PPN holdout fit provenance in {directory}")
    for role in ("train", "validation"):
        if (set(audit[role]["groups"]) != set(split[role + "_groups"])
                or set(audit[role]["view_rows"]) != set(SEEN)):
            raise ValueError(f"Unexpected {role} fit inventory")
    return norm


def interval_imus(fair, cnn, base, meta):
    # Use the original CNN's label-free interval sequences wherever available.
    array = cnn / "cache/advio_interval_sequences.npz"
    if array.exists():
        keys = fair.KEY + ["window_start", "window_end"]
        existing = pd.read_parquet(cnn / "cache/advio_interval_metadata.parquet", columns=keys + ["cache_index"])
        indices = meta[keys].merge(existing, on=keys, how="left", validate="one_to_one").cache_index
        if indices.isna().any():
            raise ValueError("IMU cache is missing intervals")
        with np.load(array) as z:
            return z["sequences"][indices.to_numpy(np.int64)]

    from dataset_interval_sequence import SensorStore, interval_sequence
    store = SensorStore(base / "sensors")
    imu = np.empty((len(meta), 120, 6), np.float32)
    # Bound the original extractor's scan to the exact same (start,end]
    # rows. It still handles duplicates, interpolation and coverage itself.
    class Interval:
        def get(self, sequence):
            return self.data
    interval = Interval()
    for seq, group in meta.groupby("sequence_id", sort=False):
        raw = store.get(seq)
        ts = raw["timestamp_s"]
        if np.any(np.diff(ts) < 0):
            raise ValueError(f"Unsorted sensor times for {seq}")
        for row in group.itertuples():
            a, b = np.searchsorted(ts, (row.window_start, row.window_end), side="right")
            interval.data = {k: v[a:b] for k, v in raw.items()}
            x, why = interval_sequence(interval, seq, row.window_start, row.window_end)
            if x is None:
                raise ValueError(f"{row.window_id}: {why}")
            imu[row.Index] = x
    return imu


def prep_directory(repo, override):
    if override:
        return Path(override).resolve()
    old = repo / "experiments/mst_resub_20261125/results/unseen"
    for d in (old / "fold_preparation", old / "cache/dev",
              HERE.parents[1] / "output/mst_resubmission_experiments_20261125/server_results/unseen/fold_preparation"):
        if (d / "fold_0/prepare.json").is_file():
            return d
    raise FileNotFoundError("Pass --ppn-prep pointing to archived PPN holdout fold directories")


def prepare(repo, cnn, fair, work, ppn_prep=None):
    cache = work / "inputs"
    source = prep_directory(repo, ppn_prep)
    folds = fair.get_folds(repo)
    with locked(work / "locks/prepare.lock"):
        if cache.exists():
            ready = read_json(cache / "ready.json")
            if tuple(ready["views"]) != SEEN or tuple(ready["training_views"]) != TRAIN:
                raise ValueError("Existing cache uses another view inventory")
            for name, check in ready["files_sha256"].items():
                if fair.digest(cache / name) != check:
                    raise ValueError(f"Prepared inputs changed: {name}")
            for fold, split in enumerate(folds):
                check_norm(fair, source / f"fold_{fold}", fold, split)
                check_norm(fair, cache / f"fold_{fold}", fold, split)
            return
        temp = Path(tempfile.mkdtemp(prefix="prepare-", dir=work))
        try:
            base = repo / "experiments/accuracy_upgrade/cache"
            frames = [pd.read_parquet(base / f"dev/fold_{fold}/train_windows.parquet",
                                      columns=fair.KEY + fair.OBS, filters=fair.NATIVE)
                      for fold in range(len(folds))]
            meta = (pd.concat(frames, ignore_index=True).drop_duplicates("window_id")
                    .sort_values("window_id").reset_index(drop=True))
            lookup = pd.read_parquet(base / "dev/deployment_feature_lookup.parquet",
                                     columns=fair.KEY + ["sampling_view", "scalar_feature_values"],
                                     filters=[("sampling_view", "in", list(SEEN))])
            if set(lookup.sampling_view) != set(SEEN):
                raise ValueError("Unexpected deterministic view in training inputs")
            scalar = np.stack([
                np.stack(meta[fair.KEY].merge(lookup.loc[lookup.sampling_view.eq(v)], on=fair.KEY,
                                              how="left", validate="one_to_one").scalar_feature_values)
                for v in SEEN], axis=1).astype(np.float32)
            if (scalar.shape != (len(meta), len(SEEN), 34) or not np.isfinite(scalar).all()
                    or not np.allclose(scalar[:, :, 0], meta.delta_h_physics.to_numpy()[:, None], atol=2e-6)):
                raise ValueError("Invalid 34-dimensional data or physical endpoints")

            for fold, split in enumerate(folds):
                directory = source / f"fold_{fold}"
                norm = check_norm(fair, directory, fold, split)
                # Reproduce all scalar means and standard deviations directly using
                # only the fold's eligible training windows and the three allowed views.
                include = meta.sequence_id.isin(split["train_groups"]) & meta.train_stride_eligible.astype(bool)
                raw = scalar[include].reshape(-1, 34).astype(np.float64)
                if (len(raw) != norm["fit_window_count"]
                        or not np.allclose(raw.mean(axis=0), norm["scalar_mean"], rtol=1e-8, atol=2e-10)
                        or not np.allclose(np.maximum(raw.std(axis=0), 1e-6), norm["scalar_std"], rtol=1e-8, atol=2e-10)):
                    raise ValueError(f"Cannot reproduce the PPN holdout scalar normalizer in fold {fold}")
                target = temp / f"fold_{fold}"
                target.mkdir()
                for name in ("prepare.json", "training_normalizer.json"):
                    shutil.copyfile(directory / name, target / name)
            imu = interval_imus(fair, cnn, base, meta)
            if imu.shape != (len(meta), 120, 6) or not np.isfinite(imu).all():
                raise ValueError("Invalid raw IMU inventory")
            np.save(temp / "imu.npy", imu)
            np.save(temp / "scalar.npy", scalar)
            meta.to_parquet(temp / "observations.parquet", index=False)
            audit = dict(windows=len(meta), views=SEEN, training_views=TRAIN,
                         excluded_deterministic_view=UNSEEN, scalar_shape=list(scalar.shape),
                         imu_shape=list(imu.shape), label_columns_read=[], ppn_normalizer_sha256=PPN_SHA,
                         scalar_moments_reproduced_folds=list(range(5)),
                         files_sha256={n: fair.digest(temp/n) for n in ("imu.npy", "scalar.npy", "observations.parquet")})
            fair.write_json(temp / "ready.json", audit)
            temp.rename(cache)
            print(json.dumps(audit), flush=True)
        finally:
            if temp.exists():
                shutil.rmtree(temp)


class HoldoutViewBank:
    """Archive's supervised L0 branch with the three allowed fixed views plus thinning."""
    def __init__(self, repo, fold, work, train):
        obs = pd.read_parquet(work / "inputs/observations.parquet")
        self.scalar = np.load(work / "inputs/scalar.npy", mmap_mode="r")
        norm = read_json(work / f"inputs/fold_{fold}/training_normalizer.json")
        if self.scalar.shape != (len(obs), 3, 34) or set(norm["train_groups"]) != set(train.sequence_id):
            raise ValueError("Unexpected training data or normalizer")
        self.mean = np.asarray(norm["scalar_mean"], np.float32)
        self.std = np.asarray(norm["scalar_std"], np.float32)
        self.times = obs.event_timestamp_s.to_list()
        self.pressures = obs.event_pressure_pa.to_list()
        self.flags = obs.event_anomaly.to_list()
        self.durations = obs.duration.to_numpy(dtype=float)

    def native(self, rows):
        return (self.scalar[rows, 0] - self.mean) / self.std

    def augment(self, rows, seed, epoch):
        values = self.scalar[rows, 0].copy()
        for index, row in enumerate(rows):
            key = f"{seed}|{epoch}|{index}|0".encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
            chosen = rng.integers(len(TRAIN))
            if chosen < len(SEEN):
                values[index] = self.scalar[row, chosen]
                continue
            prob = rng.uniform(0.3, 1.0)
            thin_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
            keep = thin_rng.random(len(self.times[row])) < prob
            keep[[0, -1]] = True
            t, p = self.times[row][keep], self.pressures[row][keep]
            logp = np.log(p / p[0])
            rates = np.diff(p) / np.diff(t)
            changes = np.diff(rates) if len(rates) > 1 else np.zeros(1)
            values[index, 4:6] = changes.mean(), changes.std()
            values[index, 7:13] = (len(t), len(t) / max(self.durations[row], 1e-12), logp.mean(),
                                   logp.std(), np.ptp(logp), self.flags[row][keep].mean())
            values[index, 15] = prob
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite augmented features")
        return (values - self.mean) / self.std


def train(repo, cnn, fair, work, fold, seed, device):
    ready_path = work / "inputs/ready.json"
    ready = read_json(ready_path)
    if tuple(ready["views"]) != SEEN or tuple(ready["training_views"]) != TRAIN:
        raise ValueError("Incorrect cache protocol")
    directory = work / f"inputs/fold_{fold}"
    check_norm(fair, directory, fold, fair.get_folds(repo)[fold])
    provenance = dict(training_views=list(TRAIN), normalizer_views=list(SEEN), held_out_view=UNSEEN,
                      checkpoint_selection_view="native", normalizer_sha256=PPN_SHA[fold],
                      imu_normalizer_sha256=fair.digest(cnn / f"normalization/fold{fold}.json"),
                      inputs_manifest_sha256=fair.digest(ready_path), fair_trainer_sha256=FAIR_SHA,
                      holdout_trainer_sha256=fair.digest(Path(__file__).resolve()))
    run = work / f"runs/fold{fold}_seed{seed}"
    complete = run / "complete.json"
    with locked(work / f"locks/fold{fold}_seed{seed}.lock"):
        if complete.exists():
            c = read_json(complete)
            if any(c.get(k) != v for k, v in provenance.items()) or c.get("checkpoint_sha256") != fair.digest(run / "best.pt"):
                raise ValueError("Existing job failed checkpoint or training provenance verification")
            return
        if (work / "results/freeze.json").is_file():
            raise RuntimeError("The evaluation checkpoint inventory has already been frozen")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is unavailable")
        write_original = fair.write_json
        def write_with_audit(path, data):
            if Path(path) == complete:
                data = {**data, **provenance}
            write_original(path, data)
        # Reuse the unchanged model, training, validation selection and checkpoint loop.
        with patch.object(fair, "ViewBank", HoldoutViewBank), patch.object(fair, "write_json", write_with_audit):
            fair.run_train(repo, cnn, work, fold, seed, device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "train"])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--cnn-root", type=Path)
    p.add_argument("--fair-root", type=Path)
    p.add_argument("--ppn-prep", type=Path)
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    repo, work = args.repo.resolve(), args.work.resolve()
    fair, cnn = configure(repo, args.cnn_root, args.fair_root)
    protected = [repo / "experiments/accuracy_upgrade", cnn, Path(fair.__file__).resolve().parents[1]]
    if any(work == src or src in work.parents or work in src.parents for src in protected):
        p.error("Use a dedicated work directory separate from the archived experiments")
    if args.stage == "prepare":
        prepare(repo, cnn, fair, work, args.ppn_prep)
    else:
        if args.fold is None or args.seed is None:
            p.error("train requires --fold and --seed")
        train(repo, cnn, fair, work, args.fold, args.seed, torch.device(args.device))


if __name__ == "__main__":
    main()
