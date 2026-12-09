#!/usr/bin/env python3
"""Estimate fold-specific low-motion input components using inner training only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gum_common import HERE, UPGRADE, load_all_dev_windows, read_json, sensor, write_json


def mad(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def detrend(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    q = t - np.mean(t)
    a = np.column_stack([np.ones(len(q)), q])
    return x - a @ np.linalg.lstsq(a, x, rcond=None)[0]


def nonoverlap(frame: pd.DataFrame) -> pd.DataFrame:
    keep = []
    for _, group in frame.groupby("sequence_id"):
        end = -np.inf
        for idx, row in group.sort_values("window_start").iterrows():
            if float(row.window_start) >= end:
                keep.append(idx)
                end = float(row.window_end)
    return frame.loc[keep].copy()


def motion_and_pressure(row: pd.Series) -> dict:
    data = sensor(str(row.sequence_id))
    t = data["timestamp_s"]
    inside = (t > float(row.window_start)) & (t <= float(row.window_end))
    values, valid = data["values"][inside], data["valid"][inside]
    acc = values[valid[:, 0], :3]
    gyro = values[valid[:, 3], 3:]
    if len(acc) < 100 or len(gyro) < 100:
        raise ValueError("insufficient IMU support")
    acc_norm = np.linalg.norm(acc, axis=1)
    gyro_norm = np.linalg.norm(gyro, axis=1)
    pt = np.asarray(row.event_timestamp_s, float)
    pp = np.asarray(row.event_pressure_pa, float)
    pres = detrend(pt, pp)
    return {
        "sequence_id": str(row.sequence_id),
        "window_id": str(row.window_id),
        "window_start": float(row.window_start),
        "window_end": float(row.window_end),
        "pressure_count": len(pp),
        "acc_count": len(acc),
        "gyro_count": len(gyro),
        "acc_norm_mad_mps2": mad(acc_norm),
        "gyro_norm_median_rps": float(np.median(gyro_norm)),
        "pressure_residuals": pres,
    }


def synchronized_residuals(row: pd.Series) -> np.ndarray:
    data = sensor(str(row.sequence_id))
    t, x, valid = data["timestamp_s"], data["values"], data["valid"]
    inside = (t > float(row.window_start)) & (t <= float(row.window_end))
    t, x, valid = t[inside], x[inside], valid[inside]
    ta, xa = t[valid[:, 0]], x[valid[:, 0], :3]
    tg, xg = t[valid[:, 3]], x[valid[:, 3], 3:]
    good = (ta >= tg[0]) & (ta <= tg[-1])
    ta, xa = ta[good], xa[good]
    xgi = np.column_stack([np.interp(ta, tg, xg[:, j]) for j in range(3)])
    z = np.column_stack([xa, xgi])
    residual = np.column_stack([detrend(ta, z[:, j]) for j in range(6)])
    scale = np.array([max(mad(residual[:, j]), 1e-12) for j in range(6)])
    keep = np.all(np.abs(residual - np.median(residual, axis=0)) <= 6 * scale, axis=1)
    return residual[keep]


def main() -> int:
    windows = load_all_dev_windows()
    base = windows.loc[
        windows["sampling_view"].eq("native")
        & windows["window_kind"].eq("duration")
        & windows["requested_duration_s"].eq(16.0)
    ].copy()
    rows, parameters = [], {"schema_version": 1, "folds": {}}
    for fold in range(5):
        split = read_json(UPGRADE / f"splits/inner_validation_fold_{fold}.json")
        sequences = set(split["inner_training_sequences"])
        candidates = nonoverlap(base.loc[base["sequence_id"].isin(sequences)])
        audited = []
        indexed = []
        for idx, row in candidates.iterrows():
            try:
                item = motion_and_pressure(row)
            except ValueError:
                continue
            audited.append(item)
            indexed.append(idx)
        audit = pd.DataFrame(audited)
        # A transparent inner-only low-motion stratum: the lowest quintile of
        # the average within-fold ranks of acceleration variation and rotation.
        score = (
            audit["acc_norm_mad_mps2"].rank(pct=True)
            + audit["gyro_norm_median_rps"].rank(pct=True)
        ) / 2
        selected = score <= 0.20
        audit["motion_rank_score"] = score
        audit["selected_low_motion"] = selected
        audit["fold_index"] = fold
        rows.append(audit.drop(columns=["pressure_residuals"]))
        selected_items = [a for a, yes in zip(audited, selected) if bool(yes)]
        pressure_residuals = np.concatenate([a["pressure_residuals"] for a in selected_items])
        sigma_p = mad(pressure_residuals)
        lag_pairs = []
        for a in selected_items:
            r = np.asarray(a["pressure_residuals"], float)
            if len(r) > 2:
                lag_pairs.append(np.column_stack([r[:-1], r[1:]]))
        pairs = np.concatenate(lag_pairs)
        rho = float(np.corrcoef(pairs.T)[0, 1])
        rho = float(np.clip(rho, -0.95, 0.95))
        selected_rows = base.loc[[idx for idx, yes in zip(indexed, selected) if bool(yes)]]
        imu = np.concatenate([synchronized_residuals(r) for _, r in selected_rows.iterrows()])
        covariance = np.cov(imu, rowvar=False, ddof=1)
        eigen = np.linalg.eigvalsh(covariance)
        if eigen.min() <= 0:
            covariance += np.eye(6) * (abs(eigen.min()) + 1e-12)
        parameters["folds"][str(fold)] = {
            "fold_id": split["fold_id"],
            "inner_training_sequences": sorted(sequences),
            "candidate_nonoverlap_16s_intervals": int(len(audit)),
            "selected_low_motion_intervals": int(selected.sum()),
            "selection_rule": "lowest quintile of mean within-fold ranks of accelerometer-norm MAD and gyro-norm median",
            "pressure_sigma_pa": float(sigma_p),
            "pressure_ar1_rho_per_native_event": rho,
            "pressure_residual_count": int(len(pressure_residuals)),
            "imu_covariance_order": [
                "acc_x_mps2", "acc_y_mps2", "acc_z_mps2",
                "gyro_x_rps", "gyro_y_rps", "gyro_z_rps",
            ],
            "imu_covariance": covariance.tolist(),
            "imu_synchronized_residual_rows": int(len(imu)),
            "classification": "empirical short-term repeatability component under inner-training low-motion conditions; not calibration-certified",
        }
    pd.concat(rows, ignore_index=True).to_csv(HERE / "low_motion_interval_audit.csv", index=False)
    write_json(HERE / "input_uncertainty_parameters.json", parameters)
    print(json.dumps(parameters, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
