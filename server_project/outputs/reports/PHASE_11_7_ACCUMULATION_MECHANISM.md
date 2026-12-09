# Phase 11.7 — Event-Count Accumulation Mechanism

## Verdict

**Partial Mechanistic Support**

Primary inference first averages the three source seeds within the same
physical interval and then treats complete ADVIO sequences or PerfLoc
collection runs as independent clusters. No event-level p-value and no
PerfLoc all-pairs interval is used as primary evidence.

## Partial R-squared

| dataset_scope | model | train_rate | tested_predictor | partial_r2 | independent_group_count |
| --- | --- | --- | --- | --- | --- |
| ADVIO | barometer_mlp_direct | causal_0p5hz | event_count | 0.44168 | 23 |
| ADVIO | barometer_mlp_direct | causal_0p5hz | duration_s | 0.0032193 | 23 |
| ADVIO | barometer_mlp_direct | native | event_count | 0.094222 | 23 |
| ADVIO | barometer_mlp_direct | native | duration_s | 0.0025969 | 23 |
| ADVIO | bounded_residual_rate | causal_0p5hz | event_count | 0.03068 | 23 |
| ADVIO | bounded_residual_rate | causal_0p5hz | duration_s | 0.017428 | 23 |
| ADVIO | bounded_residual_rate | native | event_count | 0.026289 | 23 |
| ADVIO | bounded_residual_rate | native | duration_s | 2.914e-05 | 23 |
| PerfLoc | barometer_mlp_direct | native | event_count | 0.2739 | 4 |
| PerfLoc | barometer_mlp_direct | native | duration_s | 0.0012327 | 4 |
| PerfLoc | bounded_residual_rate | native | event_count | 0.00083389 | 4 |
| PerfLoc | bounded_residual_rate | native | duration_s | 0.16924 | 4 |

## Within-interval fixed effects

| dataset | model | train_rate | beta_event_count | r2_within | n_intervals |
| --- | --- | --- | --- | --- | --- |
| ADVIO | barometer_mlp_direct | causal_0p5hz | -0.098746 | 0.56734 | 227 |
| ADVIO | barometer_mlp_direct | native | -0.012772 | 0.13541 | 227 |
| ADVIO | bounded_residual_rate | causal_0p5hz | 0.0033588 | 0.097381 | 227 |
| ADVIO | bounded_residual_rate | native | -0.0033858 | 0.056386 | 227 |
| PerfLoc | barometer_mlp_direct | native | -0.00073515 | 0.32649 | 388 |
| PerfLoc | bounded_residual_rate | native | 9.4593e-06 | 0.0050243 | 388 |

## Leave-one-sequence/run-out prediction

| dataset_scope | model | train_rate | test_rate | event_r2 | duration_r2 | event_mae_m | duration_mae_m |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ADVIO | barometer_mlp_direct | causal_0p5hz | causal_0p5hz | 0.037671 | 0.071809 | 0.22097 | 0.2212 |
| ADVIO | barometer_mlp_direct | causal_0p5hz | native | 0.40185 | 0.58099 | 0.68646 | 0.68879 |
| ADVIO | barometer_mlp_direct | native | causal_0p5hz | 0.13259 | 0.69646 | 0.065261 | 0.065183 |
| ADVIO | barometer_mlp_direct | native | native | 0.10067 | 0.10479 | 0.2287 | 0.22873 |
| ADVIO | bounded_residual_rate | causal_0p5hz | causal_0p5hz | 0.19358 | 0.27409 | 0.072263 | 0.072325 |
| ADVIO | bounded_residual_rate | causal_0p5hz | native | 0.36007 | 0.4471 | 0.056688 | 0.056585 |
| ADVIO | bounded_residual_rate | native | causal_0p5hz | 0.78871 | 0.82221 | 0.053928 | 0.053935 |
| ADVIO | bounded_residual_rate | native | native | 0.27326 | 0.27795 | 0.10847 | 0.10846 |
| PerfLoc | barometer_mlp_direct | native | causal_1hz | 0.33907 | 0.29602 | 0.036882 | 0.037316 |
| PerfLoc | barometer_mlp_direct | native | native | 0.35548 | 0.063175 | 0.11871 | 0.14825 |
| PerfLoc | bounded_residual_rate | native | causal_1hz | 0.1569 | 0.16473 | 0.013879 | 0.014126 |
| PerfLoc | bounded_residual_rate | native | native | 0.074605 | 0.8498 | 0.022256 | 0.0036783 |

## Sensitivity protocol

All 1444 predefined sensitivity rows were retained, including
anomalies retained/excluded, top-1% event-count exclusion, Huber regression,
dataset/scenario/direction splits, every source seed, and the frozen PerfLoc
interval-aggregation auxiliary view. The identity
`C = N * (C/N)` was never used as validation; event and duration rates were
estimated only from other sequences/runs.
