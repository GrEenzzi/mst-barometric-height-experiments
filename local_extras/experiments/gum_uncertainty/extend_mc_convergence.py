#!/usr/bin/env python3
"""Correct and extend the locked stratified Monte Carlo convergence check.

This is an execution-only amendment. It changes neither input distributions nor
the frozen estimator. No reference quantity value is loaded.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import yaml

from gum_common import HERE, load_native_outer_windows, sensor
from propagate_ppn_uncertainty import (
    BATCH,
    DEVICE,
    SOURCES,
    ar1,
    forward_ensemble,
    full_pressure,
    load_models,
    nominal_imu_stats,
    nominal_scalar,
    pressure_features,
)

SAMPLE_SIZES = (2000, 5000, 10000, 20000, 50000)
M = int(os.environ.get("GUM_EXTENDED_MC_SAMPLES", str(SAMPLE_SIZES[-1])))


def stratified_subset(windows: pd.DataFrame) -> pd.DataFrame:
    """Return exactly first/central/last windows per fold and horizon."""
    selected = []
    ordered = windows.sort_values(
        ["fold_index", "requested_duration_s", "sequence_id", "window_start", "window_id"]
    )
    for (_, _), group in ordered.groupby(["fold_index", "requested_duration_s"], sort=True):
        group = group.reset_index(drop=True)
        indexes = sorted(set((0, len(group) // 2, len(group) - 1)))
        if len(indexes) != 3:
            raise RuntimeError("convergence stratum has fewer than three distinct windows")
        selected.append(group.iloc[indexes])
    result = pd.concat(selected, ignore_index=True)
    if len(result) != 5 * 4 * 3 or result.window_id.duplicated().any():
        raise RuntimeError("unexpected convergence-subset cardinality")
    return result


def compact_raw_imu_draws(data, windows, covariance, draw_count, generator):
    """Replay raw IMU samples needed by the selected windows only.

    A common 100-Hz device-time key is retained across sensors and overlapping
    windows, so the locked 6x6 contemporaneous covariance is preserved without
    allocating noise for unused portions of a long sequence.
    """
    nominal, bounds = nominal_imu_stats(data, windows)
    origin = float(data["timestamp_s"].min())
    keys = []
    modality = {}
    for offset in (0, 3):
        tt, xx, left, right = bounds[offset]
        grid = np.rint((tt - origin) * 100).astype(np.int64)
        modality[offset] = (tt, xx, left, right, grid)
        for lo, hi in zip(left, right):
            keys.append(grid[lo:hi])
    unique = np.unique(np.concatenate(keys))
    key_to_pos = {int(key): i for i, key in enumerate(unique)}
    chol = torch.linalg.cholesky(
        torch.tensor(covariance, dtype=torch.float32, device=DEVICE)
    )
    z = torch.randn(
        (draw_count, len(unique), 6), generator=generator, device=DEVICE
    )
    eps = z @ chol.T
    output = torch.empty((draw_count, len(windows), 18), device=DEVICE)
    for offset in (0, 3):
        _, xx, left, right, grid = modality[offset]
        for i, (lo, hi) in enumerate(zip(left, right)):
            values = torch.tensor(xx[lo:hi], dtype=torch.float32, device=DEVICE)
            if len(values) == 0:
                values = torch.zeros((1, 3), dtype=torch.float32, device=DEVICE)
                pos = torch.zeros(1, dtype=torch.long, device=DEVICE)
            else:
                pos = torch.tensor(
                    [key_to_pos[int(key)] for key in grid[lo:hi]],
                    dtype=torch.long,
                    device=DEVICE,
                )
            perturbed = values[None, :, :] + eps[:, pos, offset : offset + 3]
            mean = perturbed.mean(1)
            std = perturbed.std(1, correction=0)
            rms = torch.sqrt(torch.mean(perturbed * perturbed, 1))
            output[:, i, offset : offset + 3] = mean
            output[:, i, 6 + offset : 9 + offset] = std
            output[:, i, 12 + offset : 15 + offset] = rms
    return output, nominal


def main() -> int:
    if M < max(SAMPLE_SIZES):
        raise ValueError(f"GUM_EXTENDED_MC_SAMPLES must be at least {max(SAMPLE_SIZES)}")
    protocol = yaml.safe_load((HERE / "gum_uncertainty_protocol.yaml").read_text())
    all_windows = load_native_outer_windows()
    subset = stratified_subset(all_windows)
    subset[["window_id", "fold_index", "sequence_id", "requested_duration_s", "window_start", "window_end"]].to_csv(
        HERE / "mc_convergence_subset.csv", index=False
    )
    rows = []
    base_seed = int(protocol["monte_carlo"]["seed"])
    params = protocol["fold_parameters"]
    draw_batch = int(os.environ.get("GUM_DRAW_BATCH", str(BATCH)))
    for (fold, sequence), frame in subset.groupby(["fold_index", "sequence_id"], sort=True):
        frame = frame.sort_values(["window_start", "requested_duration_s"]).reset_index(drop=True)
        sequence_windows = all_windows.loc[
            all_windows.fold_index.eq(fold) & all_windows.sequence_id.eq(sequence)
        ].sort_values(["window_start", "requested_duration_s"]).reset_index(drop=True)
        models, normalizer, beta = load_models(int(fold))
        data = sensor(sequence)
        nominal_imu, _ = nominal_imu_stats(data, frame)
        _, pressure_full, indexes_all, mask_all, time_all, anomaly_all = full_pressure(sequence_windows)
        lookup = pd.Series(sequence_windows.index, index=sequence_windows.window_id)
        positions = lookup.loc[frame.window_id].to_numpy(int)
        pindex = indexes_all[positions]
        pmask = mask_all[positions]
        ptime = time_all[positions]
        anomaly = anomaly_all[positions]
        sigma = float(params[str(fold)]["pressure_sigma_pa"])
        rho = float(params[str(fold)]["pressure_ar1_rho_per_native_event"])
        covariance = np.asarray(params[str(fold)]["imu_covariance"], float)
        nominal = nominal_scalar(frame, nominal_imu)
        nominal_features = torch.tensor(nominal, device=DEVICE)[None, :, :]
        nominal_physics = torch.tensor(nominal[:, 0], device=DEVICE)[None, :]
        duration = frame.duration.to_numpy(np.float32)
        outputs = {source: np.empty((len(frame), M), np.float32) for source in SOURCES}
        generator = torch.Generator(device=DEVICE)
        generator.manual_seed(base_seed + int(fold) * 100 + int(sequence[-2:]) + 500000)
        for start in range(0, M, draw_batch):
            count = min(draw_batch, M - start)
            imu_draws, _ = compact_raw_imu_draws(
                data, frame, covariance, count, generator
            )
            pressure_error = ar1(count, len(pressure_full), sigma, rho, generator)
            pressure_sequence = torch.tensor(pressure_full, device=DEVICE)[None, :] + pressure_error
            pressure = pressure_sequence[:, torch.tensor(pindex, device=DEVICE)]
            pressure_scalar, physics = pressure_features(
                pressure, ptime, pmask, duration, anomaly
            )
            base = nominal_features.expand(count, -1, -1).clone()
            pressure_only = base.clone()
            pressure_only[:, :, :16] = pressure_scalar
            imu_only = base.clone()
            imu_only[:, :, 16:] = imu_draws
            combined = pressure_scalar.new_empty((count, len(frame), 34))
            combined[:, :, :16] = pressure_scalar
            combined[:, :, 16:] = imu_draws
            cases = (
                ("pressure_only", pressure_only, physics),
                ("imu_only", imu_only, nominal_physics.expand(count, -1)),
                ("all_included", combined, physics),
            )
            for source, features, physical in cases:
                prediction = forward_ensemble(
                    models, normalizer, beta, features, physical, duration
                )
                outputs[source][:, start : start + count] = prediction.T.cpu().numpy()
        for source, values in outputs.items():
            for i, row in frame.iterrows():
                for sample_count in SAMPLE_SIZES:
                    values_n = values[i, :sample_count]
                    rows.append(
                        {
                            "window_id": row.window_id,
                            "fold_index": int(fold),
                            "sequence_id": sequence,
                            "horizon_s": float(row.requested_duration_s),
                            "source": source,
                            "mc_samples": sample_count,
                            "u_in_m": float(values_n.std(ddof=1)),
                            "q025_m": float(np.quantile(values_n, 0.025)),
                            "q975_m": float(np.quantile(values_n, 0.975)),
                        }
                    )
        print(
            f"extended convergence fold={fold} sequence={sequence} windows={len(frame)} M={M} device={DEVICE}",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(HERE / "mc_convergence_extended_raw.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

