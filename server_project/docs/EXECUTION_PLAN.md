
# ADVIO + PerfLoc（方案 B）完整执行方案与 Codex 分步指令

## 0. 项目目标

建立一个可复现的研究代码库，研究：

> 面向智能手机多楼层定位的异步、物理引导、且不确定性感知的气压相对高度测量模型。

使用：

- ADVIO：提供 iPhone IMU、非均匀气压、ARKit/VIO 轨迹和连续参考轨迹，用于密集相对高度监督与 3D/VIO 高度融合。
- NIST PerfLoc Additional Training Data：重点使用 AS4（楼梯）和 AS5（电梯），提供多款 Android 手机的传感器数据和稀疏已知三维锚点，用于跨设备、跨建筑、稀疏监督和外部验证。

模型在每个真实气压采样事件处工作，不把低频气压插值为高频伪样本。网络输出：

1. 传统气压高度增量的残差均值；
2. 输入相关的异方差；
3. 可选的运动模式概率（后续扩展，不属于 MVP）。

最终将预测的气压高度增量及其方差作为动态加权高度因子，融合到 ADVIO 的 VIO/ARKit 高度通道。

---

## 1. 不可违反的原则

1. 不允许随机划分重叠窗口。训练、验证、测试必须按完整序列、采集运行或建筑分组。
2. 不允许使用测试集统计量做归一化、温度校准、方差校准或超参数选择。
3. 不允许假设数据格式。解析前必须检查真实 CSV 表头、protobuf 定义、传感器类型和时间戳。
4. 原始数据只读，绝不覆盖；所有派生数据写入 `data/interim` 或 `data/processed`。
5. 气压数据按原生时间戳处理；可以在每两个气压事件之间编码 IMU，但不能把气压线性插值成大量训练标签。
6. 所有物理单位必须显式转换并保存在元数据中：
   - 加速度：m/s²；
   - 角速度：rad/s；
   - 压力：Pa；
   - 时间：s；
   - 位置/高度：m。
7. ADVIO 的连续参考轨迹不是完全独立的外部真值，因此论文和代码文档必须明确其生成方式和局限性。
8. PerfLoc 四部手机可能同时采集同一条运动轨迹。设备划分和运行划分要分别报告，不能把“同一运行、不同手机”误称为跨路线泛化。
9. 所有结果至少运行 5 个随机种子；保存配置、Git commit、随机种子和环境版本。
10. 每个阶段完成后必须：
    - 运行单元测试；
    - 运行最小冒烟测试；
    - 输出阶段报告；
    - 不自动进入下一阶段。

---

## 2. 推荐技术栈

- Python 3.11
- PyTorch
- NumPy
- pandas + pyarrow
- SciPy
- scikit-learn
- matplotlib
- PyYAML
- protobuf
- pytest
- tensorboard 或 CSV logger
- 可选：ruff、mypy、pre-commit

不要在 MVP 阶段引入 PyTorch Lightning、Hydra、GTSAM 或大型 Transformer。配置使用 YAML + argparse。高度因子图首先用 `scipy.sparse` 实现线性加权最小二乘。

---

## 3. 代码目录

```text
baro_height_fusion/
├── README.md
├── pyproject.toml
├── Makefile
├── .gitignore
├── configs/
│   ├── paths.example.yaml
│   ├── data.yaml
│   ├── model.yaml
│   ├── train.yaml
│   ├── fusion.yaml
│   └── experiments/
├── data/
│   ├── raw/
│   │   ├── advio/
│   │   └── perfloc/
│   ├── interim/
│   ├── processed/
│   └── annotations/
├── docs/
│   ├── DATA_SOURCES.md
│   ├── DATA_SCHEMA.md
│   ├── COORDINATE_FRAMES.md
│   ├── EXPERIMENT_PROTOCOL.md
│   └── LIMITATIONS.md
├── splits/
│   ├── advio_sequence_cv.yaml
│   ├── perfloc_run_cv.yaml
│   ├── perfloc_device_cv.yaml
│   └── cross_dataset.yaml
├── src/barofusion/
│   ├── datasets/
│   │   ├── advio.py
│   │   ├── perfloc.py
│   │   ├── canonical.py
│   │   └── sequence_dataset.py
│   ├── preprocessing/
│   │   ├── timestamps.py
│   │   ├── units.py
│   │   ├── imu_intervals.py
│   │   ├── baro_events.py
│   │   ├── anchors.py
│   │   └── normalization.py
│   ├── physics/
│   │   ├── barometric_height.py
│   │   └── filters.py
│   ├── models/
│   │   ├── imu_encoder.py
│   │   ├── baro_encoder.py
│   │   ├── async_residual_model.py
│   │   ├── uncertainty.py
│   │   └── adapters.py
│   ├── losses/
│   │   ├── dense_interval_nll.py
│   │   ├── sparse_anchor_nll.py
│   │   ├── multihorizon.py
│   │   └── regularization.py
│   ├── fusion/
│   │   ├── height_graph.py
│   │   ├── height_ekf.py
│   │   └── alignment.py
│   ├── evaluation/
│   │   ├── height_metrics.py
│   │   ├── uncertainty_metrics.py
│   │   ├── trajectory_metrics.py
│   │   ├── statistics.py
│   │   └── robustness.py
│   └── utils/
│       ├── config.py
│       ├── logging.py
│       ├── reproducibility.py
│       └── io.py
├── scripts/
│   ├── audit_advio.py
│   ├── audit_perfloc.py
│   ├── preprocess_advio.py
│   ├── preprocess_perfloc.py
│   ├── build_splits.py
│   ├── run_physics_baselines.py
│   ├── train_advio.py
│   ├── evaluate_advio.py
│   ├── evaluate_perfloc_zero_shot.py
│   ├── train_joint.py
│   ├── run_height_fusion.py
│   ├── run_robustness.py
│   └── make_paper_tables.py
├── tests/
└── outputs/
    ├── audits/
    ├── checkpoints/
    ├── metrics/
    ├── figures/
    └── reports/
```

---

## 4. 统一数据格式

每个原始序列转换成一个独立目录：

```text
data/processed/{dataset}/{sequence_id}/
├── metadata.json
├── imu.parquet
├── barometer.parquet
├── dense_reference.parquet
├── anchors.parquet
├── vio.parquet
└── events.parquet
```

### `metadata.json`

至少包含：

```json
{
  "dataset": "advio",
  "sequence_id": "advio-07",
  "device_id": "iphone_6s",
  "building_id": "unknown_or_verified_name",
  "collection_run_id": "advio-07",
  "has_dense_reference": true,
  "has_sparse_anchors": false,
  "has_vio": true,
  "pressure_original_unit": "verified_from_source",
  "acc_original_unit": "g",
  "gyro_original_unit": "rad/s",
  "time_origin_raw": 12345.0,
  "notes": []
}
```

### `imu.parquet`

```text
timestamp_s
acc_x_mps2
acc_y_mps2
acc_z_mps2
gyro_x_rps
gyro_y_rps
gyro_z_rps
acc_valid
gyro_valid
```

### `barometer.parquet`

```text
timestamp_s
pressure_pa
vendor_relative_altitude_m
pressure_valid
dt_s
```

### `dense_reference.parquet`

```text
timestamp_s
x_m
y_m
z_m
qx
qy
qz
qw
reference_source
```

### `anchors.parquet`

```text
anchor_index
timestamp_s
x_m
y_m
z_m
floor_id
anchor_source
```

### `vio.parquet`

```text
timestamp_s
x_m
y_m
z_m
qx
qy
qz
qw
source
tracking_valid
```

所有时间戳在序列内部统一减去本序列起始时间，但同时在 metadata 中保留原始时间基准。

---

## 5. 物理模型

使用相对高度对数公式作为默认物理主干：

\[
\Delta h^{phy}_{ij}
=
-\frac{R_d T_0}{g}
\ln\left(\frac{p_j}{p_i}\right)
\]

默认：

- \(R_d=287.05\ \mathrm{J/(kg\cdot K)}\)
- \(g=9.80665\ \mathrm{m/s^2}\)
- \(T_0=288.15\ \mathrm{K}\)

`T0` 只能使用训练集或固定标准值确定；不能按测试序列真值优化。另实现标准大气公式、移动平均、中值滤波、全局线性尺度/偏置等基线。

网络不从零预测高度，而是学习：

\[
\Delta \hat h_k
=
\Delta h^{phy}_k+\hat r_k
\]

以及：

\[
\hat\sigma_k^2
=
\mathrm{softplus}(s_k)+\sigma_{min}^2
\]

---

## 6. 异步事件模型

以真实气压事件 \(t_k^b\) 为时间轴。

对每个相邻气压事件区间：

\[
[t_{k-1}^b,t_k^b]
\]

收集该区间所有 IMU 样本。允许长度可变，使用：

- TCN；
- padding mask；
- masked adaptive mean/max pooling。

每个气压事件的输入包括：

```text
log(p_k / p_reference)
log(p_k / p_{k-1})
delta_p
delta_p / delta_t
second_difference
delta_t
rolling_pressure_std
rolling_pressure_slope
missingness flags
```

模型结构：

```text
Variable-length IMU interval
  -> causal TCN
  -> masked pooling
  -> 64-D interval feature

Barometer event history
  -> small MLP or GRU
  -> 32/64-D baro feature

Concatenate + dataset/device adapter
  -> causal GRU over barometer events
  -> residual mean head
  -> log-variance head
```

建议参数：

```text
imu_channels: 6
imu_tcn_channels: [32, 64, 64]
imu_kernel_size: 5
imu_dropout: 0.1
baro_hidden: 32
event_gru_hidden: 64
event_history: 8
total_parameters_target: < 500k
```

---

## 7. 统一密集—稀疏损失

### ADVIO 多时间尺度密集监督

将参考高度插值到真实气压时间戳，仅用于读取相同时间点的参考值，而不是生成气压伪样本。

对事件跨度：

```text
H = {1, 2, 4, 8}
```

构造：

\[
y_{k,H}=z^{ref}(t_k)-z^{ref}(t_{k-H})
\]

预测均值：

\[
\mu_{k,H}
=
\sum_{q=k-H+1}^{k}
\left(\Delta h_q^{phy}+\hat r_q\right)
\]

预测方差：

\[
V_{k,H}
=
\sum_{q=k-H+1}^{k}\hat\sigma_q^2+\sigma_{floor}^2
\]

损失：

\[
\mathcal L_{dense}
=
\frac{1}{2}
\left[
\frac{(y_{k,H}-\mu_{k,H})^2}{V_{k,H}}
+\log V_{k,H}
\right]
\]

### PerfLoc 稀疏锚点监督

对于相邻或合法的锚点 \(i,j\)：

\[
y_{ij}=z_j-z_i
\]

累积两个锚点时间之间的气压事件预测，使用相同的 Gaussian NLL：

\[
\mathcal L_{sparse}
=
\frac{1}{2}
\left[
\frac{(y_{ij}-\mu_{ij})^2}{V_{ij}}
+\log V_{ij}
\right]
\]

### 总损失

```text
L = lambda_dense * L_dense
  + lambda_sparse * L_sparse
  + lambda_residual * Huber(residual)
  + lambda_smooth * residual_smoothness
  + lambda_var * variance_regularization
```

默认先设置：

```text
lambda_dense = 1.0
lambda_sparse = 1.0
lambda_residual = 0.1
lambda_smooth = 0.01
lambda_var = 0.001
```

必须通过验证集选择，不得在测试集调节。

---

## 8. 数据划分

### ADVIO

- 禁止窗口随机划分。
- 首先做 sequence-level 5-fold GroupKFold。
- 若建筑身份可可靠确认，再做 leave-one-building-out。
- 所有归一化参数、温度/尺度基线、方差校准仅在训练 fold 计算。
- VIO 融合评测要保持整条序列完整。

### PerfLoc

至少报告三种协议：

1. `ADVIO -> PerfLoc zero-shot`  
   只在 ADVIO 训练，直接测试 PerfLoc AS4/AS5。

2. `Leave-one-run-out`  
   按完整采集运行分组，某一运行所有设备同时进入同一 fold，防止相同运动轨迹跨训练/测试。

3. `Paired leave-one-device-out`  
   在同一运行的其他设备训练/校准，测试未见设备。必须明确这只检验设备域差异，不检验新路线。

### 联合训练

- ADVIO 和 PerfLoc 使用独立 batch sampler；
- 每个 optimizer step 按固定比例抽取 dense batch 和 sparse batch；
- 不能因 PerfLoc 长锚点区间导致 loss 尺度失衡；
- 记录每种 loss 的未加权值和加权值。

---

## 9. 不确定度校准

训练网络输出异方差后，在验证集拟合一个正标量：

\[
\sigma^2_{cal}=\alpha\sigma^2
\]

也可以比较：

```text
scalar variance scaling
affine log-variance scaling
isotonic calibration（仅分析，不默认）
```

测试时冻结校准参数。

报告：

- Gaussian NLL；
- CRPS；
- 68%/95% 区间覆盖率；
- 区间平均宽度；
- ENCE；
- 预测标准差与绝对误差的 Spearman 相关；
- 错误检测 AUROC。

增强版使用 5 模型 deep ensemble：

\[
Var_{total}
=
\frac{1}{M}\sum_m\sigma_m^2
+
Var_m(\mu_m)
\]

---

## 10. ADVIO 高度因子图

MVP 使用气压事件时刻作为节点。对于每对相邻节点：

### VIO 因子

\[
r_k^{vio}
=
(z_k-z_{k-1})-\Delta z_k^{vio}
\]

### 气压因子

\[
r_k^{baro}
=
(z_k-z_{k-1})-\Delta \hat h_k
\]

权重：

\[
w_k^{baro}=\frac{1}{\hat\sigma_{k,cal}^2+\epsilon}
\]

加入：

- 初始高度 gauge factor；
- Huber robust loss 的迭代重加权版本；
- 可配置固定 VIO 噪声；
- 不使用测试真值调节因子权重。

首先实现线性加权最小二乘；后续再增加偏置随机游走状态。

比较：

```text
VIO only
VIO + raw physical barometer, fixed R
VIO + filtered physical barometer, fixed R
VIO + learned residual, fixed R
VIO + learned residual, predicted R
VIO + learned residual, shuffled predicted R
```

将融合后的高度与 VIO 水平轨迹组合成 3D 轨迹。轨迹评价仅允许初始平移/水平航向等预先规定的对齐，禁止使用会消除垂直尺度误差的任意 Sim(3) 对齐。

---

## 11. 实验矩阵

### 物理基线

- Apple/vendor relative altitude（若存在）
- log-pressure formula
- standard atmosphere formula
- moving average + formula
- median filter + formula
- global linear calibration
- training-only temperature/scale calibration

### 模型基线

- barometer-only MLP
- barometer-only GRU
- IMU + barometer direct regression
- physics residual, barometer-only
- physics residual, IMU + barometer
- physics residual + fixed variance
- physics residual + learned variance
- asynchronous model
- barometer interpolated-to-IMU model

### 跨数据集

- ADVIO-only -> ADVIO
- ADVIO-only -> PerfLoc zero-shot
- PerfLoc-only
- ADVIO pretrain -> PerfLoc fine-tune
- joint dense+sparse training
- shared encoder + dataset adapter
- shared encoder + device adapter
- 0/1/3/5 anchor few-shot calibration

### 消融

- remove IMU
- remove `delta_t`
- remove physics prior
- remove residual head
- remove uncertainty head
- remove adapter
- remove multi-horizon loss
- remove variance calibration
- fixed vs learned covariance
- shuffle learned covariance
- causal vs bidirectional（后者只作为离线上限）
- raw coordinate axes vs invariant magnitude/gravity features

### 鲁棒性

测试阶段注入：

- pressure offset
- linear drift
- spikes
- 5/10/20% pressure dropout
- timestamp jitter
- 0.5/1/2 s latency
- pressure downsampling
- IMU noise
- IMU random rotation
- IMU–barometer clock offset

期望模型在异常输入下提升不确定度，使融合结果不发生灾难性跳变。

---

## 12. 评价指标

### 高度

- MAE
- RMSE
- median absolute error
- P90/P95
- endpoint height error
- drift per minute
- floor-change direction accuracy
- floor-level error（有楼层标注时）

### 不确定度

- NLL
- CRPS
- 68%/95% coverage
- interval width
- ENCE
- Spearman correlation
- error-detection AUROC

### 定位

- vertical ATE
- vertical RPE
- 3D ATE
- 3D RPE
- terminal vertical error
- closure error

### 统计

- 序列或完整垂直事件为独立样本单位；
- paired bootstrap 95% CI；
- Wilcoxon signed-rank；
- 5 seeds mean ± std；
- 不允许把高度重叠窗口当独立样本做普通 t-test。

---

# 13. 一次性总指令（建议只用于让 Codex 建计划，不建议直接完成全部代码）

将以下内容原样交给 Codex：

```text
你要在当前仓库中实现一个研究级、可复现的 Python 项目，课题是：

“ADVIO + NIST PerfLoc 上的异步、物理引导、且不确定性感知的气压相对高度测量学习，并用于 ADVIO 的 VIO 高度融合。”

请先阅读仓库中的所有文件，不要覆盖已有代码。严格遵守以下规则：

1. 不要猜测 ADVIO 或 PerfLoc 的字段、单位、时间戳或 protobuf 结构；必须读取真实文件表头和官方 protobuf 定义后再实现。
2. 原始数据只读。所有输出写入 data/interim、data/processed 或 outputs。
3. ADVIO 按真实气压事件处理；禁止把低频气压插值成高频伪训练样本。
4. 训练/验证/测试按完整序列、采集运行、建筑或设备分组，禁止随机划分重叠窗口。
5. 归一化、温度/尺度校准、不确定度校准只能使用训练或验证数据。
6. 使用 Python 3.11、PyTorch、pandas/pyarrow、SciPy、scikit-learn、protobuf、pytest。
7. 模型采用轻量因果架构，总参数尽量小于 500k。
8. 网络输出物理气压高度增量的残差均值和异方差。
9. ADVIO 使用多时间尺度密集区间 Gaussian NLL；PerfLoc 使用稀疏锚点累计 Gaussian NLL。
10. 在 ADVIO 上实现一维高度因子图，将学习到的方差作为气压因子动态协方差。
11. 输出完整物理基线、学习基线、消融、零样本跨数据集、联合训练、少样本校准、鲁棒性和统计分析。
12. 每个阶段完成后运行测试，并生成 PHASE_X_REPORT.md；没有获得我的确认，不要自动进入下一阶段。
13. 数据缺失、文件无法下载或模式不明确时停止并明确报告，不要生成虚假结果。
14. 任何“跨设备”结果都要区分同一同步采集运行的 paired-device evaluation 与真正 leave-one-run-out。
15. 所有命令必须可从仓库根目录运行，所有实验配置保存为 YAML，所有输出带配置快照、随机种子和 Git commit。

现在只做以下工作：
A. 检查当前仓库；
B. 建立完整的实施计划和任务依赖；
C. 建立项目骨架、pyproject.toml、README、配置模板和空模块；
D. 编写数据路径检查与最小单元测试；
E. 生成 PHASE_0_REPORT.md。

不要下载大型数据，不要实现训练模型，不要进入下一阶段。
```

---

# 14. 分步 Codex 指令

## Phase 0：仓库骨架与规范

```text
请执行 Phase 0：建立研究项目骨架。

目标：
- 创建 pyproject.toml、README、Makefile、.gitignore；
- 创建 configs、docs、splits、src/barofusion、scripts、tests、outputs 的目录结构；
- 配置 Python 3.11；
- 添加 numpy、pandas、pyarrow、scipy、scikit-learn、torch、matplotlib、pyyaml、protobuf、pytest；
- 实现统一配置加载、随机种子、日志、路径检查；
- 创建 paths.example.yaml，不写死本机绝对路径；
- 在 README 写明数据不会提交 Git；
- 建立 tests/test_imports.py 和 tests/test_config.py；
- 运行 pytest；
- 输出 PHASE_0_REPORT.md，列出文件、命令、测试结果和下一阶段依赖。

约束：
- 不下载数据；
- 不实现模型；
- 不猜测数据格式；
- 不自动进入 Phase 1。
```

验收：

```bash
python -m pip install -e .
pytest -q
python -c "import barofusion"
```

---

## Phase 1：ADVIO 解析与数据审计

```text
请执行 Phase 1：实现 ADVIO 数据解析和审计。

先检查用户提供的 ADVIO 根目录。每个序列应通过真实文件检查确定目录结构和 CSV 表头。不要假设列顺序。

实现：
1. src/barofusion/datasets/advio.py
2. scripts/audit_advio.py
3. docs/ADVIO_FORMAT_OBSERVED.md
4. tests/test_advio_parser.py

必须读取并验证：
- iphone/accelerometer.csv
- iphone/gyroscope.csv
- iphone/barometer.csv
- iphone/arkit.csv
- ground-truth/poses.csv
- ground-truth/fixpoints.csv
- 其他实际存在且有用的文件

审计每条序列：
- 时长；
- 样本数；
- 实际采样率；
- dt 中位数、P95、最大值；
- 重复、乱序、NaN、长缺口；
- 压力范围；
- vendor relative altitude 范围；
- reference z 范围；
- ARKit 轨迹范围；
- 各传感器时间区间重叠；
- 单位和坐标系证据。

输出：
- outputs/audits/advio_sequence_report.csv
- 每条序列的 pressure/reference-z/vendor-altitude/dt/IMU-magnitude 图；
- outputs/reports/PHASE_1_REPORT.md

要求：
- 如果列名或单位与预期不同，依据真实数据适配并记录；
- 不进行训练；
- 不生成伪造的运动标签；
- 运行 pytest 和至少一个真实序列冒烟测试；
- 完成后停止。
```

验收重点：

- 23 条序列可被列出，或明确报告缺失；
- 气压、IMU、GT 时间范围可核对；
- 不存在静默单位错误。

---

## Phase 2：PerfLoc protobuf 解析与数据审计

```text
请执行 Phase 2：实现 NIST PerfLoc Additional Training Data 的解析与审计，重点是 AS4 楼梯和 AS5 电梯。

要求先读取数据包中的官方 .proto 文件并生成 Python 模块。不要手工猜 protobuf 字段。

实现：
1. src/barofusion/datasets/perfloc.py
2. src/barofusion/datasets/perfloc_proto/（生成代码及说明）
3. scripts/audit_perfloc.py
4. docs/PERFLOC_FORMAT_OBSERVED.md
5. tests/test_perfloc_parser.py

解析：
- Sensors.pbs；
- Dots.pbs；
- Metadata；
- scenario 描述表；
- dot index 与 Easting/Northing/Elevation 的对应关系；
- 设备标识、building、scenario、collection run；
- Android sensor type、单位、sensor timestamp、application timestamp。

必须识别：
- raw accelerometer；
- gyroscope（若设备提供）；
- pressure；
- dot timestamps；
- known xyz/elevation anchors。

对 AS4、AS5 每部设备/每个运行输出：
- 时长；
- IMU/pressure 样本数和采样率；
- 时间戳基准；
- 锚点数量；
- 锚点高差分布；
- 传感器与锚点时间覆盖；
- 同步四设备是否属于同一 collection_run_id；
- 缺失传感器；
- pressure 单位的证据和转换。

输出：
- outputs/audits/perfloc_sequence_report.csv
- outputs/audits/perfloc_anchor_report.csv
- 诊断图；
- outputs/reports/PHASE_2_REPORT.md

如果无法解析或缺少 proto/场景表，停止并列出用户需要补充的文件。不要伪造解析结果。
```

---

## Phase 3：统一格式、单位、时间轴和派生数据

```text
请执行 Phase 3：把 ADVIO 和 PerfLoc 转换为统一的 processed schema。

实现：
- src/barofusion/datasets/canonical.py
- preprocessing/timestamps.py
- preprocessing/units.py
- preprocessing/anchors.py
- scripts/preprocess_advio.py
- scripts/preprocess_perfloc.py
- docs/DATA_SCHEMA.md
- docs/COORDINATE_FRAMES.md

输出每条序列：
- metadata.json
- imu.parquet
- barometer.parquet
- dense_reference.parquet（ADVIO）
- anchors.parquet（PerfLoc）
- vio.parquet（ADVIO）

要求：
- 时间戳转为相对秒，但保留 raw origin；
- ADVIO accelerometer 从 g 转 m/s²；
- 根据真实文件验证压力单位后转 Pa；
- PerfLoc Android pressure 通常可能是 hPa，但必须用数据和 Android/metadata 证据验证后转换；
- 不对 barometer 重采样；
- 仅在查询参考值时允许将 dense GT 插值到真实 barometer 时刻；
- 检查写入后的数据可逆性和单调时间戳；
- 写 schema validation tests；
- 输出 PHASE_3_REPORT.md。
```

---

## Phase 4：物理基线与可行性闸门

```text
请执行 Phase 4：实现气压高度物理基线和数据可行性判断。

实现：
- physics/barometric_height.py
- physics/filters.py
- scripts/run_physics_baselines.py
- evaluation/height_metrics.py
- tests/test_barometric_height.py

基线：
1. log-pressure hypsometric formula；
2. standard atmosphere formula；
3. moving-average pressure + formula；
4. median-filter pressure + formula；
5. vendor relative altitude（ADVIO）；
6. training-only global scale+bias calibration；
7. per-sequence initial pressure reference，但不能利用测试终点真值。

ADVIO：
- 在真实气压时刻读取 reference z；
- 按 1/2/4/8 个 barometer event horizon 评价；
- 按完整序列报告；
- 垂直事件未人工标注前，仅基于 z range 和净高差做数据质量分析，不把自动阈值当最终标签。

PerfLoc：
- 仅在合法锚点区间计算累计物理高度；
- 报告每个设备、运行、AS4/AS5 的端点高度误差。

输出：
- outputs/metrics/physics_baselines_*.csv
- 代表性轨迹图；
- outputs/reports/PHASE_4_FEASIBILITY.md

可行性闸门：
- 明确有多少 ADVIO 垂直数据和 PerfLoc 非零高差锚点；
- 物理气压的净高差方向是否大体正确；
- 是否存在足够的训练/验证/测试单元；
- 若数据不足，给出停止或降级方案；
- 不训练神经网络。
```

---

## Phase 5：样本构造、分组划分和无泄漏验证

```text
请执行 Phase 5：构建异步气压事件训练样本和严格的数据划分。

实现：
- preprocessing/imu_intervals.py
- preprocessing/baro_events.py
- datasets/sequence_dataset.py
- scripts/build_splits.py
- docs/EXPERIMENT_PROTOCOL.md
- tests/test_no_leakage.py

每个 barometer event：
- 保留真实 timestamp 和 delta_t；
- 收集前一事件到当前事件的全部 IMU；
- 建立可变长度 interval、mask；
- 计算物理高度增量和 baro features；
- ADVIO 提供 event-level reference delta；
- PerfLoc 不伪造 event-level label，只保留 anchor interval membership。

划分：
- ADVIO sequence-level GroupKFold；
- PerfLoc leave-one-run-out；
- PerfLoc paired leave-one-device-out；
- cross-dataset ADVIO train -> PerfLoc test；
- 将 split 固化为 YAML；
- 归一化器仅 fit 训练组。

单元测试必须证明：
- 同一 sequence 不跨 fold；
- 同一 collection_run 在 leave-one-run-out 中不跨 fold；
- 测试集不参与 normalizer；
- 重叠 event history 不跨 split。
```

---

## Phase 6：ADVIO-only 物理残差模型

```text
请执行 Phase 6：实现并训练 ADVIO-only 的轻量异步物理残差模型，暂时不训练不确定度。

实现：
- models/imu_encoder.py
- models/baro_encoder.py
- models/async_residual_model.py
- losses/multihorizon.py
- scripts/train_advio.py
- scripts/evaluate_advio.py

模型：
- causal TCN 编码每个 barometer interval 内的可变长度 IMU；
- masked pooling；
- barometer feature encoder；
- event-level causal GRU；
- 输出 residual mean；
- 总参数 < 500k。

训练：
- physics + residual；
- H={1,2,4,8} 多 horizon Huber/MSE；
- early stopping 依据 sequence-level validation RMSE；
- 5 seeds；
- 保存 config、normalizer、checkpoint、Git commit。

比较：
- physics；
- global linear calibration；
- barometer-only residual；
- IMU+barometer residual；
- direct regression without physics。

输出：
- sequence-level metrics；
- bootstrap CI；
- representative plots；
- PHASE_6_REPORT.md。

成功标准：
- 在 sequence-level 测试中，IMU+barometer physics residual 稳定优于最佳传统基线，而不是只在训练集有效。
```

---

## Phase 7：异方差与校准

```text
请执行 Phase 7：为模型加入异方差不确定度和校准。

实现：
- models/uncertainty.py
- losses/dense_interval_nll.py
- evaluation/uncertainty_metrics.py
- scripts/calibrate_uncertainty.py

输出：
- residual mean；
- log variance；
- softplus + sigma floor；
- 对 log variance 限幅。

训练：
- 多 horizon Gaussian NLL；
- 防止通过无限增大方差逃避误差；
- validation-only variance scaling；
- 5-seed deep ensemble 作为增强实验。

报告：
- RMSE/MAE；
- NLL、CRPS；
- 68/95 coverage；
- interval width；
- ENCE；
- Spearman；
- error-detection AUROC。

消融：
- fixed variance；
- learned variance uncalibrated；
- learned variance calibrated；
- shuffled variance。

输出 PHASE_7_REPORT.md，确认预测方差是否与真实错误相关。
```

---

## Phase 8：ADVIO 到 PerfLoc 零样本跨数据集测试

```text
请执行 Phase 8：将 ADVIO 训练模型零样本应用于 PerfLoc AS4/AS5。

约束：
- 不使用 PerfLoc 标签、锚点或统计量训练/调参；
- 只允许使用训练阶段已保存的 normalizer；
- 目标序列的第一个压力值可作为相对参考，但不能用终点真值校准尺度；
- 设备/数据集 adapter 若未见过目标域，应使用 identity/default adapter。

评价：
- 每个相邻锚点区间的累计高度误差；
- 每次楼梯/电梯运行的净高差误差；
- 方向准确率；
- NLL/coverage；
- 按设备、run、AS4/AS5 分组；
- 比较物理基线、ADVIO residual、ADVIO residual+uncertainty。

输出：
- outputs/metrics/perfloc_zero_shot.csv
- 失败案例图；
- PHASE_8_REPORT.md。

必须分析：
- 单位/采样率差异；
- iPhone -> Android 域偏移；
- 模型是否比物理基线更差；
- 不确定度是否在失效设备/区间变大。
```

---

## Phase 9：PerfLoc 稀疏锚点适配（Phase 9A 已完成；9B/9C 已取消）

```text
阶段决议（2026-07-31）：
- Phase 9A 已按预注册 0/1/3/5-shot 协议完成，结论为 Stop；
- Phase 9B = cancelled；
- Phase 9C = cancelled；
- cancellation reason = Phase 9A preregistered adaptation gate failed；
- 不再训练目标域神经网络 adapter，不再进行 ADVIO+PerfLoc 联合训练。

历史计划（仅保留为版本记录，不再授权执行）：
请执行 Phase 9：实现 PerfLoc 稀疏锚点 NLL，并完成方案 B 的核心联合训练。

实现：
- losses/sparse_anchor_nll.py
- models/adapters.py
- scripts/train_joint.py

损失：
- 累积两个合法 anchor 间的 event mean；
- 累加 event variance；
- 用 anchor elevation difference 做 Gaussian NLL；
- 支持可变 anchor 间隔；
- 不给 PerfLoc 中间 event 伪造高度标签。

比较：
1. ADVIO-only；
2. PerfLoc-only sparse；
3. ADVIO pretrain -> PerfLoc fine-tune；
4. joint dense+sparse；
5. joint + dataset adapter；
6. joint + device adapter；
7. 0/1/3/5 anchor few-shot adapter calibration。

协议：
- leave-one-run-out；
- paired leave-one-device-out 单独报告；
- 所有模型 5 seeds；
- 不能让同一 run 的其他设备进入 leave-one-run-out 训练集。

输出：
- cross-dataset tables；
- per-device/per-run plots；
- adapter 参数分析；
- PHASE_9_REPORT.md。

成功标准：
- joint 或 pretrain+fine-tune 明显优于 ADVIO zero-shot；
- 未见设备结果不依赖同一运行轨迹泄漏；
- 方案 B 的统一 dense+sparse 训练逻辑通过单元测试。
```

---

## Phase 10A：ADVIO-only 高度因子融合验证

```text
本阶段只在 ADVIO 上执行一维高度因子融合，不将 PerfLoc 稀疏锚点解释为连续 VIO 轨迹。
主表仅包含 arkit_tracking_valid=true 序列；advio-23 只做 tracking-failure stress test。
节点位于原生 barometer event 时间，barometer 不插值到 VIO 频率。
协方差、bias 与门限只允许由训练/验证序列确定，不读取测试 reference 求解或调参。

实现：
- fusion/height_factor_graph.py
- fusion/robust_solver.py
- scripts/run_advio_height_fusion.py
- evaluation/fusion_metrics.py

步骤：
1. 审计 ARKit 坐标轴和重力方向；
2. 只使用预定义初始对齐，禁止用全轨迹 Sim(3) 消除高度误差；
3. 在真实 barometer event 时刻采样 VIO vertical increments；
4. 建立相邻 VIO 因子和 barometer 因子；
5. scipy.sparse 求解线性加权最小二乘；
6. 加入 Huber IRLS；
7. 以完整 sequence 为统计单位评价 vertical ATE、endpoint 误差与多尺度相对高度误差。

比较：
- VIO only；
- VIO + physical baro fixed R；
- VIO + filtered baro fixed R；
- VIO + learned residual fixed R；
- VIO + learned residual predicted R；
- predicted R shuffled；
- oracle R 只作为上限分析，不能作为正式方法。

指标：
- vertical ATE/RPE；
- 3D ATE/RPE；
- terminal vertical error；
- closure error；
- sequence-level bootstrap CI。

输出 PHASE_10A_REPORT.md。
```

---

## Phase 11：完整消融、鲁棒性和统计分析

```text
请执行 Phase 11：运行论文级完整实验。

实现：
- evaluation/robustness.py
- evaluation/statistics.py
- scripts/run_robustness.py
- scripts/make_paper_tables.py

运行：
- 全部物理和学习基线；
- 核心消融；
- 5 seeds；
- ADVIO sequence CV；
- PerfLoc zero-shot；
- PerfLoc run/device protocols；
- joint dense+sparse；
- factor graph；
- 压力 offset/drift/spike/dropout；
- timestamp jitter/latency；
- pressure downsampling；
- IMU noise/rotation；
- clock offset。

统计：
- sequence/event-level paired bootstrap；
- Wilcoxon；
- 95% CI；
- 多重比较时给出校正策略；
- 不把窗口当独立样本。

生成：
- paper_tables.xlsx 或 csv；
- paper_figures；
- FAILURE_CASES.md；
- PHASE_11_REPORT.md。
```

---

## Phase 12：复现包与论文材料

```text
请执行 Phase 12：整理可复现研究包。

要求：
- 完善 README，从空环境开始给出安装、数据放置、审计、预处理、训练、评估命令；
- 提供 configs/paper/ 下的冻结配置；
- 提供 Makefile 或 shell pipeline；
- 不包含原始受许可证保护的数据；
- 保存 split YAML、派生标注、哈希和处理日志；
- 输出模型参数量和推理时间；
- 生成 DATA_CARD.md、MODEL_CARD.md、LIMITATIONS.md；
- 汇总最终贡献、失败边界和方案 C 扩展接口；
- 运行全部测试和最小端到端复现；
- 输出 FINAL_REPRODUCIBILITY_REPORT.md。
```

---

# 15. 方案 B 成功判据

只有同时满足以下条件，才建议扩展方案 C：

1. ADVIO sequence-level 测试中，模型优于最佳训练集校准物理基线。
2. ADVIO -> PerfLoc 零样本不发生系统性灾难性退化；即使精度不提高，不确定度也应识别失效。
3. dense+sparse 联合训练或少样本 adapter 能在 PerfLoc 未见 run/设备上稳定改善。
4. 学习方差经验证集校准后覆盖率合理，且与实际误差正相关。
5. ADVIO 高度因子图中，动态协方差优于固定协方差；打乱方差后性能下降。
6. 改善不是由一条 ADVIO 序列或一部 PerfLoc 手机驱动。
7. 代码可以从冻结 split 和配置复现。

---

# 16. 方案 C 扩展接口

方案 B 代码应预留：

- `dataset_name`
- `device_id`
- `building_id`
- `collection_run_id`
- `modality_mask`
- `reference_type = dense | sparse_anchor | mode_only`
- 可选 mode head
- 可选 dataset/device adapter
- 可选 domain loss

成功后：

- MagneFi：多设备、多建筑、手机姿态、楼梯；
- IPIN：多楼层定位和稀疏评价点；
- Karande：楼梯/电梯模式监督；
- 自采数据：独立高度真值与真实跨天气验证。

不要在方案 B 阶段提前实现所有方案 C 功能，只保证数据接口可扩展。
