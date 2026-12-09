# Barometric relative-height experiments for MST

本仓库是 **2026 年 12 月 9 日的研究备份**，对应 12 月 8 日版 *Measurement Science and Technology* 稿件。按论文图表定位代码和实验，请从 [论文实验索引](docs/PAPER_EXPERIMENTS.md) 开始。仓库内的窗口预测、权重和指标可供作者复核。本次备份不改变这些材料的授权范围。

## 已备份的材料

| 位置 | 内容 |
|---|---|
| `server_project/` | 训练与评分代码、配置、数据划分、实验记录、归一化参数、权重、盲预测、逐序列指标和冻结记录。来自服务器项目工作目录，包含尚未提交到原 Git 仓库的实验产物。 |
| `local_extras/` | GUM 传播与收敛分析、最终稿 6 份可编辑插图对应的源材料与 PDF、模型选择证据和独立重放记录。详见[来源说明](local_extras/PROVENANCE.md)。 |
| `upstream/advio_repro/` | 原服务器 `configs/paths.yaml` 引用的 ADVIO 最终活动标注表。重做相关预处理时可将配置中的标注路径指向此文件。 |
| `bundles/` 与 `manifests/` | 大文件以分卷保存。清单给出每个原文件的路径、字节数、SHA-256 和所属分卷，也记录纳入范围、剔除项与原服务器环境。 |

清单包含 **12,295** 个实验及溯源文件，共 **2,291,034,364** 字节。其中 12,195 个来自服务器项目，含 1,010 个 `.pt` 文件（含开发检查点，不能将其视为同等数量的独立实验）。分卷使用普通 Git 存储，无需 Git LFS。文件名中的 `first` 和 `remaining` 是传输批次，不代表训练方法或优先级。

## 下载、恢复和核验

使用有权访问本私有仓库的 GitHub 账号执行：

```sh
git clone git@github.com:GrEenzzi/mst-barometric-height-experiments.git
cd mst-barometric-height-experiments
git checkout snapshot-2026-12-09
python3 tools/restore.py --verify-archives
python3 tools/restore.py ../mst-restored
python3 tools/restore.py ../mst-restored --verify-tree
python3 tools/check_paper_values.py ../mst-restored
```

选择一个新的或空的恢复目录；为仓库、还原树及临时文件建议预留 6 GiB 磁盘空间。恢复与统计核验只需 Python 标准库。恢复之后，`server_project/` 和 `local_extras/` 含完整的已归档文件层级。直接在 GitHub 浏览时，权重、较大的表格和预测文件通常放在分卷中。[文件清单](manifests/files.tsv)可按原文件名查询。

## 如何理解核验结果

- [数值核验](manifests/paper-values-check.txt)使用归档的结果表核对 11 组稿件数据，包括完全留出 0.75 Hz 规则下的模型、原 CNN 的 9,771 对预测、楼梯与电梯的加权结果、垂直融合及 GUM 收敛。这次没有重训模型或重跑全部原始数据。
- 学习分支仅接收惯性时序的原始 CNN、额外提供 34 个特征的原生训练 CNN、同结构的采样增强 CNN、原版 PPN 和时序 PPN 采用的输入和训练方式不同。核验时请沿用论文的序列及种子汇总顺序。留出的是软件抽稀规则。
- 负向与诊断结果保存在相应实验目录。仅原生视图训练的 34 特征 CNN 在独立 CPU 重放中未通过预设逐点阈值，独立 GPU 重放通过；两份记录均保留。最终稿六份图形文件的重建结果见[渲染核验](local_extras/paper_figures/render_verification.json)。

## 范围与数据来源

未复制原始第三方数据集、整机系统、虚拟环境、原 Git 历史或登录凭据。连续的原始或格式转换后的传感器／参考流和单序列传感器缓存不在 GitHub 内。实验用的处理后索引、窗级输入、评分所需参考值、预测和检查点在归档范围内。重复交付 ZIP 与运行时 PID 未纳入。逐文件排除记录见[排除清单](manifests/excluded-server-files.tsv)，全局规则与文件数见[快照说明](manifests/snapshot.json)。

从原始数据重跑时，按 [ADVIO 官方仓库](https://github.com/AaltoVision/ADVIO) 和 [NIST PerfLoc](https://www.nist.gov/ctl/pscr/perfloc-data) 的条款获取数据，按新环境修改 `server_project/configs/paths.yaml`。GUM 的原始传播还依赖 23 份传感器缓存；仓库保留其指纹和生成代码，本地另留了离线副本。历史脚本中的绝对路径和输出目录保留原样，适配路径后在工作副本运行。该仓库不是可直接启动的整机镜像。
