# Phase 12D 修订与可复现性报告

生成日期：2026-08-05（Asia/Shanghai）

## 1. 结论

Phase 12D 的代码、实验、统计和文稿修订已完成。两条原未被纳入汇总的 fusion 结果已在不重新训练、不改变 Huber 目标、阈值或容差的前提下完成重放；11 种方法现均达到 3 seeds × 22 sequences = 66/66 有效覆盖。主文与补充材料已使用同一 sequence-first estimand 重建，正文结论已收缩到实际证据边界。

本轮未删除或覆盖 Phase 12C 产物、historical experiments、checkpoint、原始结果、日志或旧 PDF，也未重新训练任何模型。所有新数据产物均在独立 `phase12d` 目录中。

## 2. 修改文件

### 代码与配置

- `scripts/run_advio_height_fusion.py`：增加 factorial prediction 加载、独立产物根目录、静态方差映射和 IRLS trace 记录。
- `src/barofusion/fusion/robust_solver.py`：记录每次迭代的 solution/weight change；未改变目标函数、Huber 阈值或收敛判据。
- `src/barofusion/models/factorial_residual.py`：将输出头语义更正为 source-quantile-scaled tanh（QT），去除 pure-bounding 归因。
- `scripts/run_phase12d_fusion.py`：定点重放两条非收敛结果，强制 66/66 覆盖，并以 sequence-first estimand 生成 fusion 统计。
- `scripts/build_phase12d_reproducibility.py`：生成 bounds、0.25-Hz、gate、sparse adaptation 和 covariance 的可复现性产物。
- `scripts/build_phase12d_manuscript_artifacts.py`：从底层 CSV/JSON 重建表格和图，不从论文显示数字手工修表。
- `scripts/check_phase12d_consistency.py`：新增 12 项 fail-fast 一致性检查。
- `configs/experiments/phase12d_confirmatory_tests.yaml`：在查看调整后结果前冻结 3 项 confirmatory Holm family。
- `tests/test_phase12d_outputs.py`：覆盖 fusion completeness、两条精确 repair pair、Holm family、可复现性行数和 QT 语义。

### LaTeX

- `latex_paper/main.tex`：修正摘要、贡献、方法、统计、表 VIII、结果、讨论、limitations、结论、模型命名、式号、图内标签和交叉引用。
- `latex_paper/supplement.tex`：重组为可复现性补充材料，加入完整 bounds、0.25-Hz、fusion coverage、confirmatory/exploratory tests、gate、sparse adaptation、covariance controls、checkpoint provenance 和中位轨迹。

## 3. 定点补跑和缺失原因

原始两条记录均产生有限 ATE，但在原 100 次 IRLS 迭代额度内未达到绝对 solution-change 容差 `1e-6`，因此被汇总脚本以 `robust_irls_nonconvergence` 显式过滤。原因不是 checkpoint 缺失、NaN、索引遗漏或输出未保存。

| 方法 / seed / sequence | 原状态 | Phase 12D 状态 | 最终 ATE |
|---|---:|---:|---:|
| Factorial-RU / 314159 / ADVIO-11 | 100 次，未收敛 | 103 次，收敛 | 0.3460224721 m |
| Full/dynamic / 314159 / ADVIO-14 | 100 次，未收敛 | 131 次，收敛 | 1.8973003944 m |

重放仅将 maximum iterations 从 100 增加到 1000；Huber objective、normalized-residual threshold 1.5、solution tolerance `1e-6`、训练配置和 checkpoint 均未改变。迭代 trace 已保存。

## 4. 最终 fusion coverage

| 方法 | seed 260730 | seed 20260731 | seed 314159 | 总覆盖 |
|---|---:|---:|---:|---:|
| VIO-only | 22/22 | 22/22 | 22/22 | 66/66 |
| Fixed physics/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Historical-Direct/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Factorial-DU/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Factorial-DB-QT/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Factorial-RU/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Factorial-RB-QT/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Full/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Full/dynamic | 22/22 | 22/22 | 22/22 | 66/66 |
| Full/shuffled | 22/22 | 22/22 | 22/22 | 66/66 |
| Full/constant | 22/22 | 22/22 | 22/22 | 66/66 |

新汇总脚本对缺失、NaN、失败行或非 66/66 覆盖直接退出非零状态，不再静默忽略。

## 5. 最终 estimand 与标准差

对方法 `m`、完整 sequence `i`、seed `s`：

```text
A_bar[m,i] = mean_s A[m,i,s]
ATE[m]     = mean_i A_bar[m,i]
Delta[m]   = mean_i (A_bar[m,i] - A_physics[i])
```

即先在同一 sequence 内平均 3 seeds，再对 22 个完整 ADVIO sequences 做等权 macro average。Paired bootstrap CI、Wilcoxon、Better/VIO、Better/physics 和 Delta 全部使用同一个 22 项 paired sequence array。Bootstrap cluster unit 为 `complete_ADVIO_sequence_after_seed_average`，重复 20,000 次。

Seed dispersion 继续使用 population SD，`ddof=0`；这一定义已在脚本、CSV 字段、表注、主文和补充材料中统一标注。

## 6. Holm family

Confirmatory family 固定为以下 3 项，只在此 family 内做 Holm 校正：

1. Fixed physics/static vs. VIO-only
2. Factorial-RB-QT/static vs. VIO-only
3. Factorial-RB-QT/static vs. Fixed physics/static

比较方向为 `method - reference`，负值有利于 method。其他 16 项比较列为 exploratory，保留 raw Wilcoxon p 和 paired bootstrap CI，不与 confirmatory family 混合且不做 multiplicity adjustment。Historical-Direct 与 Factorial-DU 的底层行并非完全相同（最大 sequence ATE 绝对差 0.000424163 m），因此保留独立命名，但不在 confirmatory family 中重复检验。

| Confirmatory comparison | Paired mean difference | 95% CI | raw p | Holm-adjusted p |
|---|---:|---:|---:|---:|
| Fixed physics - VIO | -0.380467 m | [-0.665301, -0.156367] | 0.001091 | 0.003274 |
| Factorial-RB-QT - VIO | -0.279991 m | [-0.581722, -0.049183] | 0.046160 | 0.092320 |
| Factorial-RB-QT - fixed physics | +0.100475 m | [-0.072272, +0.293912] | 0.406033 | 0.406033 |

Factorial-RB-QT 相对 VIO-only 只表述为“reduces mean ATE relative to VIO-only”，不声称统计显著改善。

## 7. 更新后的关键 fusion 数值

| 方法 | ATE ± population SD | Better/VIO | Delta vs. physics |
|---|---:|---:|---:|
| VIO-only | 1.156734 | 0/22 | +0.380467 |
| Fixed physics/static | 0.776268 | 18/22 | 0 |
| Historical-Direct/static | 0.845471 ± 0.057483 | 14/22 | +0.069204 |
| Factorial-DU/static | 0.845496 ± 0.057473 | 14/22 | +0.069229 |
| Factorial-DB-QT/static | 0.878388 ± 0.060209 | 13/22 | +0.102120 |
| Factorial-RU/static | 0.854161 ± 0.056560 | 14/22 | +0.077893 |
| Factorial-RB-QT/static | 0.876743 ± 0.059210 | 13/22 | +0.100475 |
| Full/static | 0.849433 ± 0.077593 | 15/22 | +0.073165 |
| Full/dynamic | 0.908053 ± 0.114660 | 14/22 | +0.131785 |
| Full/shuffled | 0.889790 ± 0.104303 | 14/22 | +0.113523 |
| Full/constant | 0.846776 ± 0.088728 | 15/22 | +0.070509 |

VIO-only 和 fixed physics 不随 seed 变化，其 population SD 为 0，主表中不重复显示。所有数值来自 `phase12d_fusion_seed_sequence.csv` 和其派生产物，未从 LaTeX 显示值反向手工填入。

## 8. 模型命名、bounds 与次要实验

正式命名已分离为 Historical-Direct、Historical-Rate-QT、Factorial-DU、Factorial-DB-QT、Factorial-RU 和 Factorial-RB-QT。QT 统一定义为 `B*tanh(raw)` 的 source-quantile-scaled tanh head，不再解释为 pure bounding。

`phase12d_bounds.csv` 包含 5 folds × 2 training views × 3 seeds = 30 行，保存 r_max/q_max、训练事件数、linear 95th percentile、二次 clipping、source split/data hash 和 checkpoint ID/hash。Direct-QT 在各 fold/training view 计算 r_max；Rate-QT 按 native fold 计算 q_max 并在 0.5-Hz 训练分支复用。该不对称 bound policy 已在方法、结果、讨论和 limitations 披露。

本轮没有删除不可复现实验：审计表明 0.25-Hz、OOD/disagreement gates、sparse adaptation 和 dynamic covariance 的代码、配置与底层结果都可完整恢复，因此均保留并补齐方法、统计和表格：

- 0.25-Hz：120/120 fold-seed-condition 行，补充材料报告四个 factorial 模型的两种 train views。
- Gates：公开 score、ADVIO validation threshold、衰减函数、target-label 非使用性、fallback 条件和比例。
- Sparse adaptation：明确为低维物理/速率参数的 analytic ridge，非神经网络梯度微调；正式 `phase9a_few_shot.csv` 派生的 144 条 device-draw 记录已公开。
- Dynamic covariance：补齐 variance head、Gaussian NLL、validation-only calibration、factor variance/clipping、within-sequence shuffled control 和 validation-mean constant control。

## 9. 仅通过措辞收缩解决的问题

以下问题未扩大实验范围，而是按实际证据收缩因果和显著性表述：

- 不再声称 pure bounding、saturation-only effect 或完全 disentangle；将 QT 解释限定为同时改变幅值、梯度和平滑饱和的完整 scaled-tanh parameterization。
- Historical-Direct 对 Historical-Rate-QT、PerfLoc 和 event-count mechanism 只是 combined historical design 的 motivating/descriptive evidence，不作为 factorial component attribution。
- bounded-branch 对比同时受不对称 source-bound policy 影响；时间组成的最清洁方向证据限定为 unbounded DU-RU 对比。
- Factorial-RB-QT 相对 VIO-only 的 Holm-adjusted p=0.09232，因此仅声称降低 mean ATE，不声称 statistically significant improvement。
- 约 0.5-Hz/0.25-Hz views 是对同一 ADVIO 采样流的因果降采样压力视图，不声称为原生多硬件采样实验。
- PerfLoc 只有 4 个 independent collection runs，388 intervals 不被当作 388 个独立重复。

## 10. 未解决项与局限

没有缺失的必需 checkpoint、fold、gate threshold、support draw、covariance 定义或 0.25-Hz prediction。但以下科学局限仍然存在，已在论文中明示：

- 未新增 `B*tanh(g/B)` 局部恒等输出头，因此不能单独归因 smooth saturation。
- 未重跑对称 bound-policy sensitivity，bounded branch 不是纯净的 time-scaling causal estimate。
- 未用所有 factorial 模型重跑 PerfLoc 和 event-count mechanism，external/mechanism 结果不扩展为 factorial attribution。
- ADVIO 并非所有 sequence 都具有完全独立的 motion-capture 垂直参考；需要真实多硬件、多环境实验。
- Fixed physics/static 仍是最强的 external/system reference；learned residual 未稳定优于它。
- Dynamic covariance 在 0/3 seeds 中击败 Full/static，不支持可用的下游 covariance advantage。

## 11. 验证与投稿前状态

- 代码回归测试：`21 passed`。
- 自动一致性检查：12/12 通过，包括 66/66 coverage、Table VIII estimand、跨文稿数字、命名唯一性、p-value family、CI cluster unit、引文和交叉引用、标签、covariance 方向、式号、正式措辞和 QT 证据边界。
- LaTeX：主文和补充材料均无 error、undefined reference、missing citation 或 overfull box。
- PDF：主文 12 页，supplement 7 页，19/19 页已渲染并逐页验收；无裁切、重叠、黑块、图表越界或错误图内标签。
- 排版：supplement 的 sparse-adaptation 长表因整体浮动产生局部留白，主文最后一页只含末尾参考文献；两处均无可读性或裁切缺陷，本轮不通过缩小字号强制压页。

结论：当前版本满足本次 Phase 12D 的投稿前一致性、可复现性和版面检查。上述科学局限是需要在稿件中保留的 evidence boundary，而非交付缺陷。

## 12. 主要输出路径

### 本地论文工程

- 审计：`latex_paper/phase_results/phase12d/audits/phase12d_audit.md`
- 一致性结果：`latex_paper/phase_results/phase12d/audits/phase12d_consistency.json`
- 本报告：`latex_paper/phase_results/phase12d/phase12d_report.md`
- 统计与可复现性数据：`latex_paper/phase_results/phase12d/metrics/`
- 生成表格：`latex_paper/phase_results/phase12d/tables/`
- 生成图：`latex_paper/phase_results/phase12d/figures/manuscript/`
- 主文：`latex_paper/main_phase12d.pdf`
- 补充材料：`latex_paper/supplement_phase12d.pdf`

### 服务器代码与实验仓库

- 仓库：`/root/autodl-tmp/baro_height_fusion`
- 产物：`/root/autodl-tmp/baro_height_fusion/outputs/phase12d/`
- 服务器报告：`/root/autodl-tmp/baro_height_fusion/outputs/phase12d/reports/phase12d_report.md`
- 服务器一致性结果：`/root/autodl-tmp/baro_height_fusion/outputs/phase12d/audits/phase12d_consistency.json`

## 13. Git 状态摘要

本次没有自动 commit。服务器 canonical repository 的基线 HEAD 为 `f47947d07b8c3689d68c5b2c5b4b65058d69b642`；Phase 12D 相关状态包含 3 个已跟踪源文件修改、6 个新配置/脚本/测试文件，以及独立的 `outputs/phase12d/` 未跟踪产物目录。本地 LaTeX 范围内 `main.tex` 和 `supplement.tex` 共计 270 行新增、120 行删除，并新增 Phase 12D 产物与后缀 PDF。工作区中其他历史未跟踪目录和文件未被清理或纳入本轮范围。
