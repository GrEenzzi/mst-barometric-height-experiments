#!/usr/bin/env python3
"""Analytical GUM propagation and JCGM-101 MC cross-check for hypsometry."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from gum_common import G, HERE, R_D, T_0, hypsometric, load_native_outer_windows, read_json


def main() -> int:
    protocol = read_json(HERE / "input_uncertainty_parameters.json")
    windows = load_native_outer_windows()
    k = R_D * T_0 / G
    rows = []
    m = 10000
    for row in windows.itertuples(index=False):
        fold = protocol["folds"][str(row.fold_index)]
        sigma = float(fold["pressure_sigma_pa"])
        rho = float(fold["pressure_ar1_rho_per_native_event"])
        pa, pb = float(row.p_start), float(row.p_end)
        lag = max(int(len(row.event_pressure_pa)) - 1, 1)
        cov = sigma * sigma * rho**lag
        cpa, cpb = k / pa, -k / pb
        u = float(np.sqrt(cpa*cpa*sigma*sigma + cpb*cpb*sigma*sigma + 2*cpa*cpb*cov))
        seed = int.from_bytes(hashlib.sha256(f"20260811|hyp|{row.window_id}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        covariance = np.array([[sigma*sigma, cov], [cov, sigma*sigma]])
        noise = rng.multivariate_normal([0.0, 0.0], covariance, size=m)
        draws = hypsometric(pa + noise[:, 0], pb + noise[:, 1])
        nominal = float(hypsometric(pa, pb))
        rows.append({
            "window_id": row.window_id, "sequence_id": row.sequence_id,
            "fold_index": int(row.fold_index), "horizon_s": float(row.requested_duration_s),
            "event_count": int(len(row.event_pressure_pa)), "p_start_pa": pa, "p_end_pa": pb,
            "pressure_sigma_pa": sigma, "pressure_rho": rho,
            "nominal_output_m": nominal, "analytic_u_in_m": u,
            "mc_mean_m": float(np.mean(draws)), "mc_bias_m": float(np.mean(draws)-nominal),
            "mc_u_in_m": float(np.std(draws, ddof=1)),
            "mc_q025_m": float(np.quantile(draws, .025)), "mc_q975_m": float(np.quantile(draws, .975)),
            "mc_samples": m,
        })
    out = pd.DataFrame(rows)
    out.to_parquet(HERE / "hypsometric_uncertainty_per_window.parquet", index=False)
    relative = np.abs(out.mc_u_in_m - out.analytic_u_in_m) / out.analytic_u_in_m
    print({"windows": len(out), "median_relative_mc_analytic_difference": float(np.median(relative)), "p95": float(np.quantile(relative,.95))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
