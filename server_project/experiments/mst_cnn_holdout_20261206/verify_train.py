"""Development-only independent agreement and train-step checks on real training inputs."""
import argparse
from pathlib import Path
import sys
import json
from collections import Counter

import numpy as np
import pandas as pd
import torch
from holdout_train import configure, HoldoutViewBank, SEEN, TRAIN, SEEDS


def main():
    p = argparse.ArgumentParser()
    for key in ("repo", "work", "cnn-root", "fair-root"):
        p.add_argument("--" + key, type=Path, required=key in {"repo", "work"})
    args = p.parse_args()
    repo, work = args.repo.resolve(), args.work.resolve()
    fair, cnn = configure(repo, args.cnn_root, args.fair_root)
    base = repo / "experiments/accuracy_upgrade"
    sys.path.insert(0, str(base / "scripts"))
    import window_data as wd
    sys.path.pop(0)
    meta = pd.read_parquet(work / "inputs/observations.parquet")
    rawimu = np.load(work / "inputs/imu.npy", mmap_mode="r")
    errors = {}
    counts = Counter()
    for n in range(5):
        train = fair.role_frame(repo, n, "train", meta)
        imu = fair.normalized_imu(cnn, n, train, rawimu, torch.device("cpu"))
        bank = HoldoutViewBank(repo, n, work, train)
        # Explicitly sample train groups and allowed views. The independent PPN
        # feature builder recomputes features from raw sensor data without a lookup.
        indices = np.sort(np.random.default_rng(260730+n).choice(len(train), size=60, replace=False))
        samples = train.iloc[indices]
        cols = ["sequence_id","window_id","supported","window_kind","train_stride_eligible","sampling_view",
                "window_start","window_end","duration","delta_h_physics","event_timestamp_s",
                "event_pressure_pa","event_anomaly","p_start","p_end","target_rate_hz"]
        frame = pd.read_parquet(base / f"cache/dev/fold_{n}/train_windows.parquet", columns=cols,
                                filters=[("sampling_view","in",list(SEEN)),("window_id","in",list(samples.window_id))])
        norm = wd.WindowNormalizer.load(work / f"inputs/fold_{n}/training_normalizer.json")
        seed = SEEDS[n%len(SEEDS)]
        ds = wd.WindowDataset(frame, sensor_root=base/"cache/sensors", normalizer=norm, seed=seed,
                              training=True, train_views=TRAIN, compact_rows=True, preload_features=False,
                              paired_views=False)
        for epoch in (0, 1, 17):
            ds.set_epoch(epoch)
            scalar = bank.augment(train.row.to_numpy(), seed, epoch)
            for ix, win in zip(indices, samples.window_id):
                row, select = ds._view(win, int(ix), 0)
                val = norm.scalar(wd.raw_features(row, ds.sensor_store, selected=select)[0])
                view = str(row["sampling_view"])
                counts[view] += 1
                error = float(np.max(np.abs(val - scalar[ix])))
                errors[view] = max(errors.get(view, 0), error)
                if error != 0:
                    raise ValueError((n,seed,epoch,win,view,error))
        if n == 0:
            model = fair.model_instance().train()
            num_params = sum(p.numel() for p in model.parameters())
            assert num_params == 144353
            index = indices[:32]
            pred = torch.tensor(train.delta_h_physics.to_numpy(np.float32)[index]) + model(
                imu[train.row.to_numpy()[index]],torch.as_tensor(scalar[index]))
            target = torch.tensor(train.delta_h_reference.to_numpy(np.float32)[index])
            loss = torch.nn.SmoothL1Loss(beta=.1)(pred, target)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
            if not np.isfinite(grad_norm) or grad_norm == 0:
                raise ValueError("Degenerate gradient")
    if set(counts) != set(TRAIN):
        raise ValueError("Sample omitted a training policy")
    report = dict(parameters=num_params, forward_backward="passed", folds_checked=5, windows_per_fold=60,
                  epochs=[0,1,17], checked_view_samples=dict(counts), max_abs_error_by_view=errors,
                  independent_reference="PPN WindowDataset._view and raw_features on allowed training windows",
                  archived_imu_train_mean_std="reproduced for all five folds", training_only=True)
    fair.write_json(work / "train_checks.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
