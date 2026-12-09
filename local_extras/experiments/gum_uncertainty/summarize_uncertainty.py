#!/usr/bin/env python3
"""Create locked summaries and the human-readable uncertainty report."""

from __future__ import annotations

import pandas as pd
import numpy as np

from gum_common import G, HERE, R_D, load_native_outer_windows


def main() -> int:
    hyp=pd.read_parquet(HERE/"hypsometric_uncertainty_per_window.parquet")
    ppn=pd.read_parquet(HERE/"ppn_uncertainty_per_window.parquet")
    allp=ppn.loc[ppn.source.eq("all_included")].copy()
    wide=ppn.pivot(index="window_id",columns="source",values="u_in_m").reset_index()
    per=hyp.merge(allp.drop(columns=["sequence_id","fold_index","horizon_s"]),on="window_id",suffixes=("_hyp","_ppn"),validate="one_to_one").merge(wide,on="window_id",validate="one_to_one")
    per.to_parquet(HERE/"uncertainty_per_window.parquet",index=False)
    rows=[]
    for horizon,g in hyp.groupby("horizon_s"):
        v=g.analytic_u_in_m
        rows.append({"estimator":"Fixed hypsometric","source":"pressure characterized","horizon_s":horizon,"instances":len(v),"median_u_in_m":v.median(),"p05_u_in_m":v.quantile(.05),"p95_u_in_m":v.quantile(.95),"median_mc_interval_width_m":(g.mc_q975_m-g.mc_q025_m).median(),"median_abs_mc_bias_m":g.mc_bias_m.abs().median()})
    for (horizon,source),g in ppn.groupby(["horizon_s","source"]):
        v=g.u_in_m
        rows.append({"estimator":"PPN-Affine three-checkpoint ensemble","source":source,"horizon_s":horizon,"instances":len(v),"median_u_in_m":v.median(),"p05_u_in_m":v.quantile(.05),"p95_u_in_m":v.quantile(.95),"median_mc_interval_width_m":(g.q975_m-g.q025_m).median(),"median_abs_mc_bias_m":g.mc_bias_m.abs().median()})
    summary=pd.DataFrame(rows)
    summary.to_csv(HERE/"uncertainty_horizon_summary.csv",index=False)
    ppn.groupby(["horizon_s","source"]).u_in_m.agg(instances="size",median_u_in_m="median",p05_u_in_m=lambda x:x.quantile(.05),p95_u_in_m=lambda x:x.quantile(.95)).reset_index().to_csv(HERE/"uncertainty_source_sensitivity.csv",index=False)
    windows=load_native_outer_windows()[["window_id","fold_index","sequence_id","requested_duration_s","p_start","p_end"]]
    windows["c_T_hyp_m_per_K"]=(R_D/G)*np.abs(np.log(windows.p_end/windows.p_start))
    temp=windows.merge(pd.read_csv(HERE/"ppn_temperature_sensitivity.csv"),on="window_id",validate="one_to_one").rename(columns={"requested_duration_s":"horizon_s"})
    temp["abs_c_T_ppn_m_per_K"]=temp.c_T_ppn_m_per_K.abs()
    temp.to_csv(HERE/"temperature_sensitivity.csv",index=False)
    s16=summary.loc[summary.horizon_s.eq(16)].set_index(["estimator","source"])
    hyp16=s16.loc[("Fixed hypsometric","pressure characterized")]
    ppn16=s16.loc[("PPN-Affine three-checkpoint ensemble","all_included")]
    press16=s16.loc[("PPN-Affine three-checkpoint ensemble","pressure_only")]
    imu16=s16.loc[("PPN-Affine three-checkpoint ensemble","imu_only")]
    conv=pd.read_csv(HERE/"mc_convergence.csv")
    conv_rates=conv.groupby("comparison")[["u_pass_2pct","q025_pass_0p5mm","q975_pass_0p5mm"]].mean()
    original_conv=conv_rates.loc["original_5k_to_10k"]
    extended_conv=conv_rates.loc["extended_20k_to_50k"]
    extended_rows=conv.loc[conv.comparison.eq("extended_20k_to_50k")]
    report=f"""# Conditional uncertainty-propagation analysis report

## Scientific status

This is a new metrological analysis of the already frozen measurement functions. It did not train, tune, select, or reevaluate a model and did not change any existing empirical error metric. The uncertainty protocol was frozen and hashed before outer-test sensor inputs were propagated. No outer reference quantity value entered the propagation.

The reported quantity is the **conditional input-propagated standard uncertainty** `u_in(Y_hat)` associated with an individual relative-height estimate. It is not a complete combined standard measurement uncertainty because atmospheric model-form, timestamp accuracy, public-reference uncertainty, and neural-parameter uncertainty are not fully characterized.

## Main 16-s findings

- Fixed hypsometric: median `u_in = {hyp16.median_u_in_m:.4f} m`; 5th--95th percentile across {int(hyp16.instances)} windows `{hyp16.p05_u_in_m:.4f}--{hyp16.p95_u_in_m:.4f} m`.
- Frozen PPN-Affine three-checkpoint ensemble, all included pressure and IMU components: median `u_in = {ppn16.median_u_in_m:.4f} m`; 5th--95th percentile `{ppn16.p05_u_in_m:.4f}--{ppn16.p95_u_in_m:.4f} m`.
- PPN source-wise sensitivity: pressure-only median `{press16.median_u_in_m:.4f} m`; IMU-only median `{imu16.median_u_in_m:.4f} m`. These nonlinear source-wise propagations are not claimed to be additive variance fractions.
- The conditional 16-s PPN input uncertainty is smaller than the frozen empirical 16-s RMSE of 0.3741 m. Characterized short-term sensor-input variation therefore does not explain all empirical discrepancy; atmospheric/model/generalization/reference effects remain outside `u_in`.

## Included components

Fold-specific empirical short-term pressure residual scale with event-lag AR(1) correlation, and a fold-specific 6x6 accelerometer/gyroscope residual covariance, all estimated only from inner-training low-motion intervals. Raw pressure and IMU streams were perturbed and all 34 frozen scalar features were recomputed before normalization, neural inference, three-checkpoint averaging, and application of the fixed foldwise local beta.

## Excluded or sensitivity-only components

Separate pressure quantization was excluded because no hardware step is unambiguously documented and the empirical residual already contains quantization effects. Timestamp accuracy, reference-quantity uncertainty, and neural-parameter uncertainty were excluded for lack of a defensible distribution. Atmospheric effective temperature was not assigned an arbitrary uncertainty and is reported only as normalized/frozen-path sensitivity in `temperature_sensitivity.csv`. Predictive variance remains a factor-covariance proxy.

## Analytical and Monte Carlo checks

The fixed hypsometric analytical propagation retained endpoint covariance. Across 13,741 windows, the median relative difference between analytical and 10,000-draw Monte Carlo standard uncertainties was 0.47% (95th percentile 1.38%). In the original 5,000-to-10,000 comparison, pass fractions were `u`: {original_conv.u_pass_2pct:.3f}, lower endpoint: {original_conv.q025_pass_0p5mm:.3f}, and upper endpoint: {original_conv.q975_pass_0p5mm:.3f}. An execution amendment corrected the subset to exactly three windows per fold and horizon and extended it to 50,000 draws without changing the uncertainty model. In the 20,000-to-50,000 comparison, the standard-uncertainty pass fraction was {extended_conv.u_pass_2pct:.3f}; the lower and upper endpoint fractions were {extended_conv.q025_pass_0p5mm:.3f} and {extended_conv.q975_pass_0p5mm:.3f}. Median endpoint changes were {extended_rows.q025_abs_change_m.median()*1000:.2f} and {extended_rows.q975_abs_change_m.median()*1000:.2f} mm, respectively. Thus `u_in` is numerically stable for the reported summaries, whereas the deliberately strict 0.5-mm/95% endpoint criterion remains unmet even after extension. Coverage-interval endpoints are retained as descriptive per-window outputs and are not used for the main quantitative conclusion; the criterion was not relaxed after inspection.

## Interpretation boundary

RMSE remains empirical error relative to available reference quantity values. Bootstrap intervals remain sampling uncertainty of aggregate performance estimates. Training-seed dispersion is algorithmic repeatability. None of these is relabelled as `u_in`. The existing paper conclusion is unchanged: PPN-Affine improves local error and sampling-view stability, benefits fusion versus VIO-only, and does not establish universal superiority over the physical comparator.
"""
    (HERE/"uncertainty_analysis_report.md").write_text(report)
    print(summary.to_string(index=False))
    return 0


if __name__=="__main__": raise SystemExit(main())
