"""Build a reader-facing HTML summary beside the synchronized run artifacts."""
from pathlib import Path
import csv,json,html,sys
from datetime import datetime,timedelta,timezone

a=Path(sys.argv[1]).resolve();root=a/'server_results'
def records(path):
    with (root/path).open() as f:return list(csv.DictReader(f))
def js(path):return json.loads((root/path).read_text())
def fmt(x,places=4):return f'{float(x):.{places}f}'
def ci(row,prefix):return f'[{float(row[prefix+"_ci025"])*1000:+.2f}, {float(row[prefix+"_ci975"])*1000:+.2f}]'
def table(labels,rows):
    head=''.join('<th>'+html.escape(k)+'</th>' for k in labels)
    values=''.join('<tr>'+''.join('<td>'+html.escape(str(k))+'</td>' for k in row)+'</tr>' for row in rows)
    return '<table><thead><tr>'+head+'</tr></thead><tbody>'+values+'</tbody></table>'
info=js('independent_verification.json');env=js('input_manifest.json');dr=js('paired_diagnostics/paired_summary.json');xs=records('unseen/paired_summary.csv');component=records('components/summary/condition_means.csv');matched=js('cnn/results/summary.json')['sequence_macro_16s_rmse_m'];delta=info['ppn_minus_fair_cnn'];freeze=js('unseen/unseen_freeze.json');gpu=env['gpu']; tz=timezone(timedelta(hours=8));start=datetime.fromisoformat(info['training_start_utc']).astimezone(tz);end=datetime.fromisoformat(info['verified_utc']).astimezone(tz);d=(end-start).total_seconds()/60
path='server_results/'
body=[f'<h1>MST 重投实验结果</h1><p>2026-11-25，北京时间。{html.escape(gpu)}。首项训练于 {start:%H:%M:%S} 启动，{end:%H:%M:%S} 完成逐窗核验，历时 {d:.1f} 分钟。五折、三个种子下共训练 60 个模型。种子为 260730、20260731、314159。</p>']
body+=['<h2>1. 留出确定性 0.75 Hz</h2><p>15 个 PPN 从头重训。拟合归一化器前排除 0.75 Hz 行，训练保留 native、0.5 Hz、0.25 Hz 和随机稀疏化。主要分析使用固定局部增益 β=1，另在每折原生视图的内验证集选 β 作敏感性分析。按全部 15 个检查点的哈希冻结后，从保留端点的原生事件生成 0.75 Hz 视图，对相同的 3,257 个 16 s 窗口配对。两种视图共享序列、参考高度与窗口端点。此结论只覆盖本次重训中留出的确定性保留规则，随机增强的有效事件率可能覆盖相近范围。</p>']
rows=[]
for v,method in [('unit_gain','固定 β=1'),('inner_native_gain','内验证选 β')]:
    for estimand,label in [('ensemble','先平均三个预测'),('mean_of_seed_metrics','先计算各个种子指标')]:
        r=next(r for r in xs if r['analysis']==v and r['estimand']==estimand);rows.append([method,label,fmt(r['native_rmse_m']),fmt(r['unseen_rmse_m']),f"{1000*float(r['delta_rmse_m']):+.2f}",ci(r,'delta_rmse_m'),fmt(1000*float(r['paired_prediction_mae_m']),2)])
body.append(table(['局部增益','三种子汇总','原生 RMSE (m)','0.75 Hz RMSE (m)','RMSE 差 (mm)','差值 95% CI (mm)','同窗平均 |预测变化| (mm)'],rows));body.append('<p>差值方向为 0.75 Hz 减原生。置信区间采用 23 条完整序列配对重采样 10,000 次。已对两种汇总顺序分别命名，逐次预测的绝对差和总体误差变化是不同量。敏感性分析逐折 β 为 '+', '.join(str(v['sensitivity_beta']) for v in freeze['folders'])+'。</p>')
body.append('<p>按主文局部精度表采用的逐种子汇总方式，换用留出的规则后，平均 RMSE 增加 7.07 mm，同一窗口两次预测的平均绝对差为 59.28 mm。按稳定性图采用的集成预测方式，两者分别为 4.96 mm 和 52.99 mm。这次对照支持在这一特定留出规则下总体精度变化较小，单窗预测仍对保留哪些事件敏感。</p>')
body.append('<h2>2. 尺度、漂移率与累计锚</h2><p>仅尺度项与仅漂移率项各重训 15 个模型，在所有窗口和序列损失中禁用相应的输出贡献。训练预算与完整模型相同。受限头沿用完整模型的折内增益、锚参数及候选融合协方差。解除累计限制的对照复用相同的完整模型预测和 β，各折 τ 均为无穷。局部窗口独立计算。终点与累计偏离在相邻 H=1 原生事件上计算，遇索引间隔则分段重置。高度与链指标按 23 条序列计，融合遵循原协议的 22 条序列。</p>');names={'full_anchor':'完整 PPN，有锚','full_no_anchor':'完整 PPN，无累计限幅','scale_only':'仅尺度项，有锚','drift_only':'仅漂移率项，有锚','fixed':'固定测高公式'};lookup={r['variant']:r for r in component};body.append(table(['条件','原生 16 s RMSE (m)','链终点绝对误差 (m)','最大累计偏离的序列均值 (m)','融合 ATE (m)'],[[val,*[fmt(lookup[k][m]) for m in ['rmse16_native_m','mean_segment_terminal_abs_error_m','max_contiguous_abs_deviation_m','vertical_ate_m']]] for k,val in names.items()]));body.append('<p>固定测高公式的累计偏离为零，因为偏离以该公式为基准。各条件在其他视图的 RMSE、同一窗口的预测变化和序列配对区间见完整表格。</p>')
body.append('<p>以完整模型为参照，仅尺度模型的局部 RMSE 高 0.0343 m（95% 区间 0.0048 至 0.0671 m），仅漂移率模型低 0.0059 m（−0.0231 至 0.0086 m）。仅漂移率模型的链终点误差高 0.0751 m（0.0129 至 0.1427 m）。在相同模型预测上解除累计限幅后，链终点误差增加 0.2971 m（0.0533 至 0.5979 m），融合 ATE 增加 0.0771 m（−0.0244 至 0.2292 m）。这里的区间均为按序列配对重采样的描述性区间，未作多重校正。</p>')
body.append('<h2>3. 输入信息匹配的 CNN–BiLSTM</h2><p>保留原 120×6 IMU 时序分支和固定测高基准，在回归层额外提供相同的 34 维压力／时间、策略及 IMU 摘要。新 CNN 有 144,353 个参数，原 CNN 有 135,649 个，原 PPN 估计路径有 6,786 个。新 CNN 同时获得 PPN 的训练视图增强。五折内训练／验证并冻结 15 个检查点。各模型在相同 23 条序列、同一组 3,257 个窗口和同一参考上比较。</p>');body.append(table(['模型','16 s 序列宏平均 RMSE (m)'],[[name,fmt(matched[k])] for k,name in [('physics_rmse_m','固定测高公式'),('original_cnn_rmse_m','原 CNN–BiLSTM'),('fair_cnn_rmse_m','补齐输入与增强的 CNN–BiLSTM'),('ppn_rmse_m','原完整 PPN-Affine')]]));low,high=delta['paired_sequence_bootstrap95_m'];body.append(f'<p>PPN 减新 CNN 的平均配对差为 {delta["mean_m"]:+.4f} m，序列 bootstrap 95% 区间 [{low:+.4f}, {high:+.4f}] m。23 条序列中有 {delta["ppn_lower_count"]} 条 PPN 的 RMSE 更低。此补充比较的区间为描述性区间，未作多重校正。</p>')
body.append('<p>补齐信息后，CNN 的平均误差数值最低。原 CNN 与新 CNN 的差值涉及新增输入和训练增强两项变化。PPN 与新 CNN 共用测试划分、种子和指标，训练损失与早停方式各沿用原协议。CNN 按验证序列平均 16 s RMSE 选择检查点，PPN 按验证窗口汇总的 16 s RMSE 选择。参数量描述估计路径的规模，推理时延与能耗需另外测定。</p>')
body.append(f'<h2>4. 局部高度与轨迹融合</h2><p>原稿结果按完整序列逐一复算。22 条共有序列中，两项误差均下降 {dr["both_improve_count"]} 条，仅局部 RMSE 下降 {dr["local_only_improves_count"]} 条，仅融合 ATE 下降 {dr["fusion_only_improves_count"]} 条，两项均未下降 {dr["neither_improves_count"]} 条。原局部高度比较的 Holm 校正 p=0.1210，融合与固定因子的比较 p=0.1870。</p><img src="server_results/paired_diagnostics/sequence_pairs.png" alt="逐序列局部 RMSE 和融合 ATE 配对变化">')
links={'unseen/paired_summary.csv':'未见策略汇总与置信区间','unseen/paired_per_sequence.csv':'未见策略逐序列结果','components/summary/condition_means.csv':'组件均值、稳定性与融合','components/summary/paired_summary.csv':'组件配对区间','cnn/results/paired_by_sequence.csv':'公平 CNN 逐序列对照','paired_diagnostics/sequence_pairs.csv':'局部和融合结果配对','independent_verification.json':'独立核验记录','input_manifest.json':'输入文件来源与哈希'};body.append('<h2>原始结果与核验</h2><ul>'+''.join(f'<li><a href="{path}{k}">{v}</a></li>' for k,v in links.items())+'</ul>')
css='body{font:16px/1.55 -apple-system,BlinkMacSystemFont,"Helvetica Neue",sans-serif;color:#192c39;max-width:1060px;margin:40px auto;padding:0 22px}h1{font-size:1.85em}h2{font-size:1.3em;margin-top:2rem}table{border-collapse:collapse;width:100%;font-size:0.92em}th,td{border-bottom:1px solid #cfdae0;text-align:left;padding:8px 12px 8px 0}th{background:#f0f5f7}img{max-width:100%}a{color:#13516c}'
(a/'RESULTS.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>MST 重投实验结果</title><style>'+css+'</style><main>'+''.join(body)+'</main></html>')
