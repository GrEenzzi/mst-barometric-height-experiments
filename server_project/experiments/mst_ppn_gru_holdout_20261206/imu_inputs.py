"""Native 120 x 6 IMU windows used by the archived ADVIO CNN, indexed by physical interval."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

# Digests of the original CNN input corpus and its inner-training fold normalizers.
EXPECTED_ARRAY = "f621b889c2bbb1ff300e37c6003a06ef3ce97a50c58dcc98502dde8bd6ae597e"
EXPECTED_METADATA = "43eb8deb78c9b07ba9fdbb5258c3b896515ac5a694b9f3364e00257964ce89e4"
EXPECTED_NORMALIZERS = (
    "94a614d397c645fa3b86943b2a6d2754cd28b1930deb62f53ee2053b751bffd0",
    "9463c0075a69352df334ddff9ee54c0737da3bd1ba5077cbe402333b3f7fcd53",
    "4ddf68c63682880ecb5eb4b9527065b0f1a1b495d5abe0819e9449955f9a68d1",
    "f4a3aac7df000c07ecd262d74cd157a3b4c85df3be5796058a33c5d24ef25e70",
    "51553a39e6a7e682498b3d8e17e485bd8a8524ccc27059fdcc9bd87eb5a15ff6",
)
CHANNELS = ["acc_x_mps2", "acc_y_mps2", "acc_z_mps2", "gyro_x_rps", "gyro_y_rps", "gyro_z_rps"]
INPUT_COLUMNS = ["window_id", "sequence_id", "cache_index", "window_start", "window_end", "train_stride_eligible"]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


class ImuBank:
    """Return identical normalized IMU arrays for all pressure sampling views of a window.

    The existing sensor cache resamples only (start, end] via the CNN implementation.
    For each fold check both the training inventory and its independently computed moments.
    No height reference or pressure sampling policy is used by this branch.
    """
    def __init__(self, repo, fold):
        repo = Path(repo)
        fold = int(fold)
        if fold not in range(len(EXPECTED_NORMALIZERS)):
            raise ValueError(f"Unknown fold {fold}")
        cnn = repo / "experiments/tian2026_cnn_bilstm_cross_dataset"
        index_path = cnn / "cache/advio_interval_metadata.parquet"
        array_path = cnn / "cache/advio_interval_sequences.npz"
        norm_path = cnn / f"normalization/fold{fold}.json"
        self.normalizer_sha256 = digest(norm_path)
        if (self.normalizer_sha256 != EXPECTED_NORMALIZERS[fold]
                or digest(index_path) != EXPECTED_METADATA or digest(array_path) != EXPECTED_ARRAY):
            raise ValueError("The IMU archive differs from the original CNN inputs")
        frame = pd.read_parquet(index_path, columns=INPUT_COLUMNS)
        frame = frame.sort_values("cache_index", ignore_index=True)
        if (frame.window_id.duplicated().any() or (frame.window_end <= frame.window_start).any()
                or not np.array_equal(frame.cache_index, np.arange(len(frame)))):
            raise ValueError("Invalid physical window index")
        with np.load(array_path) as archive:
            raw = archive["sequences"]
        if raw.shape != (len(frame),120,6) or raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ValueError("Unexpected ordered IMU input array")
        norm = json.loads(norm_path.read_text())
        split = yaml.safe_load((repo / "splits/advio_grouped_cv.yaml").read_text())["folds"][fold]
        if (norm["fold"] != fold or norm["channels"] != CHANNELS or norm["perfloc_used"]
                or set(norm["train_groups"]) != set(split["train_groups"])
                or set(norm["outer_test_groups_excluded"]) != set(split["test_groups"])
                or set(split["train_groups"]) & (set(split["test_groups"]) | set(split["validation_groups"]))):
            raise ValueError("IMU normalization fold/provenance mismatch")
        keep = frame.sequence_id.isin(split["train_groups"]) & frame.train_stride_eligible.fillna(False)
        train_ids = frame.loc[keep, "window_id"].tolist()
        id_hash = hashlib.sha256("\n".join(train_ids).encode()).hexdigest()
        if (id_hash != norm["training_window_id_sha256"] or len(train_ids) != norm["fit_intervals"]
                or len(train_ids)*120 != norm["fit_samples"]):
            raise ValueError("IMU normalization training window mismatch")
        # Population moments recomputed solely on the exact archived native training intervals.
        train = raw[keep.to_numpy()].astype(np.float64)
        if (not np.allclose(train.mean(axis=(0,1)), norm["mean"], rtol=1e-10, atol=1e-12)
                or not np.allclose(train.std(axis=(0,1)), norm["raw_population_std"], rtol=1e-10, atol=1e-12)):
            raise ValueError("Failed to reproduce archived IMU training moments")
        del train
        self.normalized = (raw - np.asarray(norm["mean"],np.float32)) / np.asarray(norm["std_for_transform"],np.float32)
        self.normalized[...,np.asarray(norm["sigma_below_1e-6"],bool)] = 0.
        self.index = dict(zip(frame.window_id,frame.cache_index))
        self.audit = dict(fold=fold, normalizer_sha256=self.normalizer_sha256, metadata_sha256=EXPECTED_METADATA,
                          imu_array_sha256=EXPECTED_ARRAY, native_train_window_ids_sha256=id_hash,
                          n_train_intervals=len(train_ids), n_intervals=len(frame),
                          metadata_columns=INPUT_COLUMNS, recomputed_training_moments=True,
                          shape_per_window=[120,6], channel_order=CHANNELS)

    def lookup(self, window_ids):
        indices = np.fromiter((self.index[window] for window in window_ids),dtype=np.int64)
        return self.normalized[indices]

    def attach(self, batch):
        return {**batch, "ordered_imu": torch.from_numpy(self.lookup(batch["window_id"]))}
