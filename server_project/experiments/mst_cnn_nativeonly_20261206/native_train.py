#!/usr/bin/env python3
"""Fit the expanded 34-scalar + IMU CNN to native windows only; no thinned views in training or in normalization."""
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
SEEN = ("native",)
TRAIN = SEEN
EPS = 1e-6
UNSEEN = "causal_0p75hz"
HERE = Path(__file__).resolve().parent
FAIR_SHA = "4be38fb62a7f09d687421b2ef2a5099e65605599d98f4cb2967ab4583a19b140"
NAMES = ['physics_delta_h_m', 'log_pressure_ratio', 'pressure_delta_10pa', 'pressure_slope_pa_s', 'pressure_curvature_mean', 'pressure_curvature_std', 'duration_s', 'event_count', 'realized_event_rate_hz', 'relative_pressure_mean', 'relative_pressure_std', 'relative_pressure_range', 'anomaly_fraction', 'pressure_valid_fraction', 'temporal_coverage', 'view_target_rate_hz', 'imu_mean_acc_x_mps2', 'imu_mean_acc_y_mps2', 'imu_mean_acc_z_mps2', 'imu_mean_gyro_x_rps', 'imu_mean_gyro_y_rps', 'imu_mean_gyro_z_rps', 'imu_std_acc_x_mps2', 'imu_std_acc_y_mps2', 'imu_std_acc_z_mps2', 'imu_std_gyro_x_rps', 'imu_std_gyro_y_rps', 'imu_std_gyro_z_rps', 'imu_rms_acc_x_mps2', 'imu_rms_acc_y_mps2', 'imu_rms_acc_z_mps2', 'imu_rms_gyro_x_rps', 'imu_rms_gyro_y_rps', 'imu_rms_gyro_z_rps']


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
    audit=read_json(directory/"prepare.json")
    norm=read_json(directory/"training_normalizer.json")
    if not (fair.digest(directory/"training_normalizer.json")==audit["normalizer_sha256"]
            and tuple(audit["stored_views"])==SEEN and tuple(audit["augmentation"])==TRAIN
            and audit["fold"]==split["fold_id"] and set(norm["train_groups"])==set(split["train_groups"])
            and norm["scalar_feature_names"]==NAMES and audit["normalizer_fit_rows"]==norm["fit_window_count"]
            and norm["fit_window_count"]==audit["train"]["view_rows"]["native"]
            and audit["validation"]["view_rows"]["native"]>0 and norm["scalar_mask"][15]
            and np.array_equal(norm["scalar_mask"], np.asarray(norm["scalar_raw_std"]) < EPS)
            and np.allclose(norm["scalar_std"], np.where(norm["scalar_mask"], 1.,norm["scalar_raw_std"]),rtol=0,atol=0)):
        raise ValueError(f"Invalid native-only normalizer provenance: {directory}")
    for role in ("train","validation"):
        if set(audit[role]["groups"])!=set(split[role+"_groups"]) or set(audit[role]["view_rows"])!={"native"}:
            raise ValueError("Unexpected role inventory")
    return norm


def normalize_scalar(raw,normdict):
    """Fold's native fit applied to any view. Inactive dims always map to zero."""
    x=(np.asarray(raw,np.float32)-np.asarray(normdict["scalar_mean"],np.float32))/np.asarray(normdict["scalar_std"],np.float32)
    x[...,np.asarray(normdict["scalar_mask"],bool)]=0.
    if not np.isfinite(x).all():
        raise ValueError("Non-finite normalized scalar")
    return x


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


def prepare(repo, cnn, fair, work):
    cache = work / "inputs"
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
                # Only native rows with inner-training stride eligibility enter scaler fit.
                include=meta.sequence_id.isin(split["train_groups"]) & meta.train_stride_eligible.astype(bool)
                raw=scalar[include,0,:].astype(np.float64)
                fitrows=meta.loc[include]
                vr=meta.sequence_id.isin(split["validation_groups"]) & meta.requested_duration_s.eq(16.)
                if raw.shape[0]<1 or not np.all(raw[:,15]==-1.) or not np.isfinite(raw).all():
                    raise ValueError("Non-native, empty or nonfinite training data")
                sd=raw.std(axis=0)
                mask=sd<EPS
                norm=dict(scalar_feature_names=NAMES,scalar_mean=raw.mean(axis=0).tolist(),scalar_raw_std=sd.tolist(),
                          scalar_std=np.where(mask,1.,sd).tolist(),scalar_mask=mask.tolist(),
                          scalar_mask_epsilon=EPS, fit_window_count=len(raw), train_groups=sorted(fitrows.sequence_id.unique()),
                          views=["native"],train_window_ids_sha256=hashlib.sha256(("\n".join(sorted(map(str,fitrows.window_id)))+"\n").encode()).hexdigest())
                target=temp/f"fold_{fold}"
                target.mkdir()
                fair.write_json(target/"training_normalizer.json",norm)
                audit=dict(fold=split["fold_id"],normalizer_sha256=fair.digest(target/"training_normalizer.json"),
                           stored_views=list(SEEN),augmentation=list(TRAIN),normalizer_fit_rows=len(raw),
                           train={"groups":norm["train_groups"],"view_rows":{"native":len(raw)}},
                           validation={"groups":sorted(meta.loc[vr,"sequence_id"].unique()),"view_rows":{"native":int(vr.sum())}},
                           constant_scalar_indices=np.flatnonzero(mask).tolist())
                fair.write_json(target/"prepare.json",audit)
                check_norm(fair,target,fold,split)
            imu = interval_imus(fair, cnn, base, meta)
            if imu.shape != (len(meta), 120, 6) or not np.isfinite(imu).all():
                raise ValueError("Invalid raw IMU inventory")
            np.save(temp / "imu.npy", imu)
            np.save(temp / "scalar.npy", scalar)
            meta.to_parquet(temp / "observations.parquet", index=False)
            audit = dict(windows=len(meta), views=SEEN, training_views=TRAIN,
                         excluded_deterministic_view=UNSEEN, scalar_shape=list(scalar.shape),
                         imu_shape=list(imu.shape), label_columns_read=[], normalizer_views=list(SEEN), scalar_mask_epsilon=EPS,
                         fold_audit_sha256={str(f):fair.digest(temp/f"fold_{f}/prepare.json") for f in range(len(folds))},
                         files_sha256={n: fair.digest(temp/n) for n in ("imu.npy", "scalar.npy", "observations.parquet")})
            fair.write_json(temp / "ready.json", audit)
            temp.rename(cache)
            print(json.dumps(audit), flush=True)
        finally:
            if temp.exists():
                shutil.rmtree(temp)


class NativeViewBank:
    """One native observation per physical training interval per epoch."""
    def __init__(self,repo,fold,work,train):
        self.raw=np.load(work/"inputs/scalar.npy",mmap_mode="r")
        self.norm=read_json(work/f"inputs/fold_{fold}/training_normalizer.json")
        ids=hashlib.sha256(("\n".join(sorted(map(str,train.window_id)))+"\n").encode()).hexdigest()
        if self.raw.shape[1:]!=(1,34) or set(self.norm["train_groups"])!=set(train.sequence_id) or ids!=self.norm["train_window_ids_sha256"]:
            raise ValueError("Scalar fit rows do not match archived optimizer rows")

    def native(self,rows):
        return normalize_scalar(self.raw[rows,0],self.norm)

    def augment(self,rows,seed,epoch):
        # The original trainer calls this interface once per epoch. Deliberately no draw.
        return self.native(rows)


def train(repo, cnn, fair, work, fold, seed, device):
    ready_path = work / "inputs/ready.json"
    ready = read_json(ready_path)
    if tuple(ready["views"]) != SEEN or tuple(ready["training_views"]) != TRAIN:
        raise ValueError("Incorrect cache protocol")
    directory = work / f"inputs/fold_{fold}"
    norm=check_norm(fair, directory, fold, fair.get_folds(repo)[fold])
    if fair.digest(directory/"prepare.json") != ready["fold_audit_sha256"][str(fold)]:
        raise ValueError("Fold preprocessing changed after preparation")
    provenance = dict(training_views=list(TRAIN), normalizer_views=list(SEEN), held_out_view=UNSEEN,
                      checkpoint_selection_view="native", normalizer_sha256=fair.digest(directory/"training_normalizer.json"),
                      constant_scalar_indices=np.flatnonzero(norm["scalar_mask"]).tolist(),
                      native_trainer_sha256=fair.digest(Path(__file__).resolve()),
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
        with patch.object(fair, "ViewBank", NativeViewBank), patch.object(fair, "write_json", write_with_audit):
            fair.run_train(repo, cnn, work, fold, seed, device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "train"])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--cnn-root", type=Path)
    p.add_argument("--fair-root", type=Path)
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
        prepare(repo, cnn, fair, work)
    else:
        if args.fold is None or args.seed is None:
            p.error("train requires --fold and --seed")
        train(repo, cnn, fair, work, args.fold, args.seed, torch.device(args.device))


if __name__ == "__main__":
    main()
