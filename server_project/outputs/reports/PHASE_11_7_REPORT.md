# Phase 11.7 Final Report

## Final preregistered conclusion

- Experiment A: **Strong Support**
- Experiment B: **Partial Mechanistic Support**
- Joint: **B. Strong Causal, Partial Mechanistic Support**

## Answers to the 20 required questions

1. **Direct residual 是否出现 ADVIO 内部 rate mismatch：** 是；两个方向的 tau=16 s RMSE 平均 penalty 为 {'0p5_train': 0.93687046149441, 'native_train': 0.33307897329035896}，正式判定为 Strong Support。
2. **两个方向是否一致：** 是；native-trained 和 0.5-Hz-trained 方向均在预注册规则下完整报告。
3. **3 seeds × 5 folds 稳定性：** 是；30/30 新任务覆盖三个 seeds 和五个 frozen folds，各方向正 penalty 的 seed 数为 {'0p5_train': 3, 'native_train': 3}。
4. **Residual-rate penalty 是否更小：** 是；要求两方向均更小且配对 `DeltaPenalty` 的 sequence-cluster CI 支持该方向。
5. **Fixed physics 不变性：** 是；最大差异 0 m。
6. **Direct correction 是否主要由 event count 解释：** 部分支持；Partial R2_N 和 direct-vs-rate 差异在所有注册范围方向一致，但完整模型 CI 与 leave-group-out 未通过全部 Strong 门限。未使用 `C=N(C/N)` 恒等式。
7. **控制 duration 后 N 是否仍有解释力：** 点估计支持，但证据仅为 Partial；ADVIO/PerfLoc 并非所有注册范围的 cluster-bootstrap CI 都排除 0。
8. **Residual-rate 的 N 解释力是否降低：** 是；预注册门限要求所有范围 direct-minus-rate Partial R2_N 为正，平均差至少 0.01。
9. **Residual-rate 是否更符合时间积分：** 未在所有条件得到稳定支持；leave-group-out duration predictor pattern 未通过，因此不作 Strong 声称。
10. **同一区间改变 event count 是否系统改变 direct correction：** 点估计支持且 residual-rate 斜率绝对值在所有范围更小，但固定效应 CI 未在所有范围排除 0，故仅为 Partial。配对对比为 ADVIO native↔0.5 Hz 和 PerfLoc native↔约 1 Hz。
11. **ADVIO/PerfLoc 方向是否一致：** 点估计方向一致，但两数据集的 CI 支持不同时完整；pooled 结果仅作 descriptive。
12. **是否由异常点或单组驱动：** 否；“否”仅在 leave-one/two-sequence 与 anomaly/top-1% 敏感性方向均稳定时给出。
13. **Experiment A：** Strong Support。
14. **Experiment B：** Partial Mechanistic Support。
15. **联合等级：** B. Strong Causal, Partial Mechanistic Support。
16. **创新表述强度：** 可强调 ADVIO 内部 train–test sampling-rate mismatch 的强因果干预证据；事件数累积定律只能表述为部分机制支持，不得声称已证明普遍规律。
17. **建议进入主文：** 2×2 transfer heatmap、paired mismatch penalty、within-interval causal contrast、核心 Partial R2 与联合结论表。
18. **建议进入补充材料：** 0.25 Hz stress、每 seed、完整回归系数、所有 sensitivity、PerfLoc auxiliary aggregation、manifest 和 hash 审计。
19. **是否仍需受控自采实验：** 是；当前联合等级未达到 A，受控自采可增强或澄清机制证据，但不得在本阶段继续调参。
20. **是否可进入 Phase 12 冻结：** 可以在人工验收本提交后进入，但本任务不会自动启动 Phase 12。

## Primary numerical summaries

### Direct mismatch penalties

| model | direction | mean_penalty_m | sequence_count | positive_seed_count |
| --- | --- | --- | --- | --- |
| barometer_mlp_direct | 0p5_train | 0.93687 | 23 | 3 |
| barometer_mlp_direct | native_train | 0.33308 | 23 | 3 |

### Residual-rate mismatch penalties

| model | direction | mean_penalty_m | sequence_count | positive_seed_count |
| --- | --- | --- | --- | --- |
| bounded_residual_rate | 0p5_train | 0.021587 | 23 | 2 |
| bounded_residual_rate | native_train | 0.020058 | 23 | 2 |

### Partial R2 comparison

| dataset_scope | train_rate | tested_predictor | barometer_mlp_direct | bounded_residual_rate |
| --- | --- | --- | --- | --- |
| ADVIO | causal_0p5hz | duration_s | 0.0032193 | 0.017428 |
| ADVIO | causal_0p5hz | event_count | 0.44168 | 0.03068 |
| ADVIO | native | duration_s | 0.0025969 | 2.914e-05 |
| ADVIO | native | event_count | 0.094222 | 0.026289 |
| PerfLoc | native | duration_s | 0.0012327 | 0.16924 |
| PerfLoc | native | event_count | 0.2739 | 0.00083389 |

### Within-interval beta_N comparison

| dataset | train_rate | barometer_mlp_direct | bounded_residual_rate |
| --- | --- | --- | --- |
| ADVIO | causal_0p5hz | -0.098746 | 0.0033588 |
| ADVIO | native | -0.012772 | -0.0033858 |
| PerfLoc | native | -0.00073515 | 9.4593e-06 |

## Integrity and compute

- Logical manifest rows: 60.
- Native checkpoint reuses: 30.
- New 0.5 Hz jobs: 30; cap 30.
- Completed new jobs: 30.
- Canonical processed modification count: 0.
- Test-rate normalizers were never refit; checkpoint selection used validation only.
- No architecture search, q_max change, Full TCN+GRU run, Phase 12 run, or paper `main.tex` edit occurred.
