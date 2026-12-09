# MST 稿件的实验与恢复后文件索引

本索引对应 **2026-12-08 修订稿**。正文表 1 是相关工作，表 2 列出不确定度影响量，图 1 是模型示意。这三项没有独立训练任务。正文其余图表与补充材料的实验来源如下。表中数值保留论文精度，适合在解包后抽查。完整性校验应使用归档清单中的哈希。

## 路径与实验单位

下列 `scripts/`、`configs/`、`splits/`、`src/`、`outputs/`、`data/processed/indexes/` 和 `experiments/` 均相对于恢复后的 **`server_project/`**。来自作者本机的测量不确定度与绘图材料归入 **`local_extras/`**。索引标注的本地文件名可在该层按文件名检索。请按恢复说明解包所需分卷。服务器目录名与论文表号无关，例如归档的 `table2_final_advio_height.csv` 用于正文图 3。

- **ADVIO** 有 23 条序列。五折的外测序列互斥，重叠窗口随整条序列分配。三种子为 `260730`、`20260731`、`314159`。每个完整的五折三种子拟合共有 15 个检查点。折分见 `splits/advio_grouped_cv.yaml`。用于多个模型对比的 16 s 测试集有 3,257 个物理窗口。
- **两种汇总顺序**。局部精度主结果先在每条序列、每个种子上算 RMSE，再平均种子，最后等权平均 23 条序列。集成结果先对同一窗口的三次预测取均值，再算序列指标。成对预测变化量是相同窗口的两个预测之差的绝对值，区别于两个 RMSE 的有符号差值。正文新增模型对比使用完整序列的 10,000 次配对 bootstrap。事件级因子分析沿用其单独的统计配置。
- **融合** 使用 22 条序列，仅该项排除视觉跟踪发散的 ADVIO-23。原始确认性检验家族包含三个双侧 Wilcoxon 符号秩检验，对应局部高度与固定公式、融合与固定因子、融合与 VIO-only，用 Holm 校正。逐模型、组件及留出规则的配对区间为描述性结果。
- **PerfLoc** 的统计单位为录制运行，同次佩戴三部手机的区间不能作为三次独立运行。AS4 有两次楼梯运行，AS5 有两次电梯运行。主结果等权平均运行。按区间数加权的合并结果另报。
- **处理后索引** 包括 `data/processed/indexes/advio_event_horizons.parquet`、`advio_time_horizons.parquet`、`baro_events.parquet` 和 `perfloc_anchor_intervals.parquet`。索引、冻结预测与原始第三方传感器记录用途不同。从头训练时应按数据说明准备对应输入和依赖。

## 正文图表

| 稿件位置 | 恢复后优先查看的实现与结果 | 可抽查的数值或设计 |
| --- | --- | --- |
| 图 1，PPN-Affine 结构 | `experiments/accuracy_upgrade/scripts/models.py`、`train_window.py`、`physics_anchor.py`。绘图源按 `figure1_ppn_affine_overview.py` 检索。 | 34 个标量输入，预测尺度与漂移率。高度路径 6,786 个参数，计数不含 65 个辅助方差头参数。 |
| 表 3，采集条件 | `experiments/accuracy_upgrade/cache/final_locked/perfloc/` 下的 `features.parquet`、`labels.parquet` 与运行、设备标识配对。 | 同次 AS4 运行 2017111601 的三部手机共享 91 对相邻锚点。以各区间压力事件数除以该手机首末事件时长，取区间中位数，Samsung 为 5.91、Nexus 6 为 32.61、LG 为 76.94 events/s。这是实测报告率。 |
| 表 4，内部验证消融 | `experiments/accuracy_upgrade/scripts/run_ablation.py` 与 `experiments/accuracy_upgrade/tables/table6_ablation.csv`。L0 选择另见补充 S1。 | 匹配预算的 L0：16 s RMSE / 融合 ATE 为 0.3613 / 0.7621 m。去掉频率增强为 0.3510 / 0.8296 m，去掉物理偏差正则为 0.3503 / 0.7614 m，去掉 IMU 为 0.3526 / 0.8607 m。 |
| 图 2a，初始事件级跨采样对比 | `scripts/run_phase11_7_rate_training.py`、`run_phase11_7_cross_rate_inference.py`，读 `outputs/metrics/phase11_7_rate_transfer_sequence.csv`、`phase11_7_mismatch_penalties.csv`。 | 初始直接残差在 native→0.5 Hz 和反方向的 16 s 失配惩罚为 0.3331 / 0.9369 m；Initial-RQT 对应 0.0201 / 0.0216 m。惩罚为异视图测试 RMSE 减同视图测试 RMSE。 |
| 图 2b，匹配的事件级因子实验 | `scripts/run_phase12c_factorial_training.py`、`evaluate_phase12c_factorial.py`。见 `outputs/phase12c/metrics/factorial_mismatch_penalties.csv`、`factorial_main_effects.csv` 和 `outputs/phase12c/audits/factorial_evaluation_audit.json`。 | DU、DQT、RU、RQT × 两种训练视图 × 五折 × 三种子，共 120 项拟合；完整推断清单有 360 项。针对无界输出，Rate 减 Direct 在 native 训练时为 +0.3514 m，在 0.5 Hz 训练时为 −0.5133 m。因子效应记录的序列 bootstrap 为 20,000 次。 |
| 表 5，五种窗口模型 | 模型、拟合协议、汇总分列在下一节。原五视图 CNN 的结果见 `experiments/mst_resub_20261125/results/cnn/results/summary.json` 与 `paired_by_sequence.csv`。 | 逐行核对标准 native、留出协议 native、留出 0.75 Hz、同窗变化量四项。0.75 Hz 是软件保留规则，同一窗口的两个压力端点、IMU 及标签保持不变。 |
| 图 3，局部相对高度 | `experiments/accuracy_upgrade/accuracy_upgrade_per_sequence.csv` 和 `tables/table2_final_advio_height.csv`（后者在同一实验目录）。 | 2、4、8、16 s 的 RMSE 依次为 PPN 0.1705、0.2516、0.3145、0.3741 m，固定公式 0.1777、0.2708、0.3553、0.4219 m。16 s 改善 16/23，Holm 校正后 p = 0.1210。 |
| 图 4，冻结集成的采样稳定性 | `experiments/accuracy_upgrade/results/final_locked/rate_robustness.csv` 或同一实验的 `tables/table3_rate_transfer_robustness.csv`。 | 原五视图训练，报告其中四个视图。集成 native RMSE 为 0.3706 m；0.5 Hz、0.25 Hz、随机抽稀分别比 native 高 0.21、0.70、1.42 mm。 |
| 表 6，条件输入传播不确定度 | 在 `local_extras/` 中查找 `gum_uncertainty_protocol.yaml`、`estimate_input_uncertainty.py`、`propagate_hypsometric_uncertainty.py`、`propagate_ppn_uncertainty.py`、`summarize_uncertainty.py`、`uncertainty_horizon_summary.csv` 与 `mc_convergence*.csv`。 | 四个时长的窗口数依次为 3,556、3,510、3,418、3,257，共 13,741。每窗 10,000 次模拟。16 s 固定公式与 PPN 的条件标准不确定度中位数为 0.2241 / 0.1524 m。60 个分层选取的窗口延长至 50,000 次，全部满足 2% 收敛标准。温度另做敏感性分析。 |
| 表 7，尺度、漂移与累积界限 | `experiments/mst_resub_20261125/components/` 和该实验下 `results/components/summary/condition_means.csv`、`per_sequence.csv`、`paired_changes_vs_full.csv`。 | 尺度单项、漂移单项独立重训；去掉累计界限沿用完整模型权重。在保留 / 去掉界限两行，局部 RMSE 都为 0.3741 m，段终端误差为 0.7600 / 1.0571 m，最大累积偏离为 0.4688 / 0.9932 m。段由连续原始事件索引的 H=1 增量组成。 |
| 图 5，逐序列局部与融合比较 | `experiments/mst_resub_20261125/orchestration/paired_diagnostics.py`、该实验的 `results/paired_diagnostics/sequence_pairs.csv` 和 `paired_summary.json`。融合源表在 `experiments/accuracy_upgrade/results/final_locked/fusion_per_sequence.csv`。 | 22 条共有序列中，两指标均改善 7 条、仅局部改善 8 条、仅融合改善 1 条、均未改善 6 条。ATE 分别为 PPN 0.8025、固定因子 0.7763、VIO-only 1.1567 m。PPN 对后两者的 Holm 校正 p 分别为 0.1870 和 0.0086。 |
| 表 8，结果总览及跨域迁移 | 表 8 汇集上述实验。PerfLoc 另见 `experiments/accuracy_upgrade/accuracy_upgrade_per_run.csv`、`results/final_locked/perfloc_predictions_evaluated.parquet`。CNN 跨域结果见 `experiments/tian2026_cnn_bilstm_cross_dataset/results/perfloc_run_results.csv`。 | 楼梯等权运行 MAE：PPN 0.2208、固定公式 0.2317、原 CNN 0.2373 m。电梯：PPN 0.4622、固定公式 0.2898 m。CNN+34 和 temporal PPN 仅在 ADVIO 作论文比较。 |

## 表 5 与 0.75 Hz 留出试验

单位为 m，最后一列为 mm。三列 RMSE 均先算每个种子的序列 RMSE，再平均种子与序列。原始 PPN 与增强 CNN 的“标准 native”来自含 0.75 Hz 的五视图拟合，留出协议中的同名模型重新用四视图拟合。两种 native-only CNN 沿用已有 native 权重。temporal PPN 仅进行了四视图拟合。

| 模型和参数数目 | 标准 native | 留出协议 native | 留出 0.75 Hz | 同窗绝对变化 |
| --- | ---: | ---: | ---: | ---: |
| 原 CNN，135,649 | 0.4267 | 0.4267 | 0.4267 | 0.0 |
| native-only CNN + 34，144,353 | 0.3486 | 0.3486 | 0.3505 | 18.6 |
| 增强 CNN + 34，144,353 | 0.3577 | 0.3546 | 0.3532 | 15.8 |
| 原 PPN-Affine，6,786 | 0.3741 | 0.3787 | 0.3858 | 59.3 |
| temporal PPN，7,682 | 未做 | 0.3759 | 0.3787 | 47.1 |

## 补充材料 S1–S11

本节的 S 编号是**补充章节**。括号内单列补充表号，便于按表检索。

| 章节（表） | 内容与恢复位置 |
| --- | --- |
| S1（表 S1） | 冻结的五折、单种子 260730 的损失选择。见 `experiments/accuracy_upgrade/tables/focused_round2_loss_ranking.csv` 和同实验 `results/dev/evaluations/focused_r2__ppn_affine__fold*__seed260730__L*.json`。L0、L3、L9 的合格折数为 3、2、2，平均分为 0.8395、0.8448、0.9803。 |
| S2（表 S2） | 34 个特征的顺序和定义。见 `experiments/accuracy_upgrade/scripts/window_data.py`。前 16 个为压力、采样与质量描述量，后 18 个为六轴 IMU 的均值、标准差和均方根。 |
| S3（无表） | 训练时的序列组合损失见 `experiments/accuracy_upgrade/scripts/train_window.py` 与同实验的配置。训练链使用连续 16 s 窗口。正文表 7 段终点计算使用原生 H=1 增量。 |
| S4（表 S3） | 冻结折分见 `splits/advio_grouped_cv.yaml`。例如第 0 折，内验证 04/06/14/20，外测 01/05/15/22。其余为内训练。 |
| S5（表 S4） | 采样实现见 `experiments/accuracy_upgrade/scripts/window_data.py`、`configs/base.yaml`（同实验内）。原训练使用 native、0.75、0.5、0.25 Hz 及随机抽稀，内验证使用 native、0.5、0.25 Hz。原稳定性评估使用 native、0.5、0.25 Hz 和随机抽稀。额外的四视图拟合在训练、归一化与模型选择时均排除确定性的 0.75 Hz。 |
| S6（表 S5） | 原 PPN 的四视图重新拟合。见 `experiments/mst_resub_20261125/unseen/train.py`、`unseen/evaluate.py`、`results/unseen/paired_summary.csv` 与 `unseen_complete.json`（位于同一结果目录）。每折验证选择的 β 均为 1。三种子指标均值的同窗变化为 59.3 mm，先集成预测则为 53.0 mm。本节还给出表 7 的组件协议，并说明五视图增强 CNN 的特征一致性与原 CNN 参照。 |
| S7（表 S6） | PerfLoc 四次运行的原始预测与运行表见正文表 8 对应行。AS4 的 2017101603 / 2017111601 有 91 / 273 个手机区间，AS5 的 2017111702 / 2017111703 有 18 / 6 个。等权平均四次运行，固定公式 / PPN 的 MAE 为 0.2608 / 0.3415 m；等权平均所有 388 个区间时为 0.2679 / 0.2647 m。 |
| S8（表 S7） | 四视图增强 CNN。见 `experiments/mst_cnn_holdout_20261206/holdout_train.py`、`holdout_eval.py`、`verify.py`。在同目录 `work/results/` 找 `freeze.json`、`scored_windows.parquet`、`paired_per_sequence.csv`、`paired_summary.csv` 和 `independent_verification.json`。先集成预测的 native / 留出 RMSE 为 0.3507 / 0.3494 m。 |
| S9（表 S8） | 两种 native-only CNN。原 CNN 的训练与冻结实现位于 `experiments/tian2026_cnn_bilstm_cross_dataset/src/`。两视图前向验证位于 `experiments/mst_original_cnn_holdout_20261206/` 的 `primary/`、`score/`、`validation/primary_original_replay.json`，共 9,771 个窗口–种子对，预测逐对一致。新增 34 特征的 native-only 拟合见 `experiments/mst_cnn_nativeonly_20261206/native_train.py`、`native_eval.py`、`work/results/paired_summary.csv`、`work/results/independent_gpu_prediction_replay.json`。按内训练 native 数据，第 13–16 特征在各折标准化后屏蔽。 |
| S10（表 S9） | 带 IMU 序列的 temporal PPN。见 `experiments/mst_ppn_gru_holdout_20261206/gru_ppn.py`、`gru_train.py`、`temporal_eval.py`、`work/results/paired_summary.csv`、`work/results/independent_scores.json` 及 `work/results/independent_gpu_replay.json`。输入为 34 个标量与 120×6 IMU 序列，GRU 末状态维度为 8。先集成预测的 native / 留出 RMSE 为 0.3648 / 0.3652 m。 |
| S11（无表） | 原始实现入口为 `experiments/accuracy_upgrade/scripts/` 下的 `window_data.py`、`train_window.py`、`models.py`、`physics_anchor.py`、`evaluate_dev.py`、`run_focused.py`、`run_final_locked.py`。事件索引约定见 `src/barofusion/preprocessing/baro_events.py`。 |

## 如何核对图与数值

1. 按归档说明完成哈希校验。若只核对论文数字，先恢复相关实验的配置、统计表和成对预测。冻结检查点重放、从头重训需要额外依赖，均应在副本上执行。
2. 两视图实验按物理窗口与种子配对，核对窗口 ID、原始压力端点、IMU 区间和参考值，然后分别计算序列 RMSE 和预测变化。不可将 9,771 个窗口–种子对当作 9,771 个独立序列。原 PPN 的三种子指标与集成预测宜同时核对。
3. 图 1 为结构图。图 2 的两个面板可按 `build_reader_revision_artifacts.py` 查找 `figure2_initial_rate_transfer` 和 `figure3_matched_interaction`。图 3 和图 4 的绘图输入是上表列明的两个 CSV；前者平均种子指标，后者先集成预测。图 5 的归档生成文件为 `experiments/mst_resub_20261125/results/paired_diagnostics/sequence_pairs.pdf`。
4. 解释留出规则与跨域结果时请保留原实验边界。ADVIO 的减采样是同一部 iPhone 上的事后事件保留规则。PerfLoc 更换了设备、携带方式、轨迹及参考来源，仅有每类两次独立运行。条件输入传播不确定度仅涵盖给定条件下的压力和 IMU 分量。
