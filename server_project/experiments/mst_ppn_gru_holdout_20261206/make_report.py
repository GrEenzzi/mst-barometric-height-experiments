"""Render an offline Chinese summary from verified experimental output."""
import csv
import json
from html import escape
from pathlib import Path
import sys

root=Path(sys.argv[1])
results=root/'results'
assert json.loads((results/'independent_scores.json').read_text())['verified']
with (results/'paired_summary.csv').open() as f:
    summary = {r['estimand']:{k:float(v) for k,v in r.items() if k!='estimand'} for r in csv.DictReader(f)}
primary = summary['mean_of_seed_metrics']

def table(headers, records):
    tags=lambda tag, row: ''.join(f'<{tag}>{escape(str(v))}</{tag}>' for v in row)
    return '<table><thead><tr>'+tags('th',headers)+'</tr></thead><tbody>'+''.join('<tr>'+tags('td',row)+'</tr>' for row in records)+'</tbody></table>'

def results_table(row):
    records=[]
    for model,label,n in [('ppn','原版 PPN-Affine','6,786'),('gru','PPN-Affine＋IMU 时序','7,682'),('cnn','增强版 CNN–BiLSTM','144,353')]:
        records.append([label,n,f'{row[model+"_native_rmse_m"]:.4f}',f'{row[model+"_unseen_rmse_m"]:.4f}',f'{1000*row[model+"_delta_rmse_m"]:+.2f}',f'{1000*row[model+"_paired_prediction_mae_m"]:.2f}'])
    records.append(['固定气压测高公式','0',f'{row["physics_rmse_m"]:.4f}',f'{row["physics_rmse_m"]:.4f}','0.00','0.00'])
    return table(['模型','高度估计参数','原生 RMSE（m）','留出 0.75 Hz RMSE（m）','RMSE 变化（mm）','同窗预测绝对变化（mm）'],records)

def paired_table(row):
    records=[]
    for ref, label in [('ppn','时序 PPN 减原版 PPN'),('cnn','时序 PPN 减增强 CNN')]:
        for m,metric in [('native_rmse_m','原生 RMSE'),('unseen_rmse_m','留出 0.75 Hz RMSE'),('paired_prediction_mae_m','同窗预测绝对变化')]:
            key=f'gru_minus_{ref}_{m}'
            records.append([label,metric,f'{1000*row[key]:+.2f}',f'[{1000*row[key+"_ci025"]:+.2f}, {1000*row[key+"_ci975"]:+.2f}]',f'{int(row[key+"_n_lower"])}/23'])
    return table(['比较','指标','差值（mm）','描述性 95% 配对区间（mm）','时序 PPN 较低的序列'],records)

def summary_sentence(ref,label):
    parts=[]
    for m,s in [('native_rmse_m','原生'),('unseen_rmse_m','留出 0.75 Hz')]:
        k=f'gru_minus_{ref}_{m}'
        direction='低' if primary[k]<0 else '高'
        parts.append(f'{s} RMSE {direction} {abs(primary[k])*100:.2f} cm')
    return f'与{label}相比，时序版的'+ '，'.join(parts)+'。'
rows=[]
for seed in [260730,20260731,314159]:
    r=summary[f'seed_{seed}']
    rows.append([str(seed), *[f'{r[k]:.4f}' for k in ['gru_native_rmse_m','gru_unseen_rmse_m','ppn_unseen_rmse_m','cnn_unseen_rmse_m']], f'{r["gru_paired_prediction_mae_m"]*1000:.2f}'])
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PPN-Affine 加入 IMU 时序的对照实验</title>
<style>body{{max-width:1040px;margin:36px auto;padding:0 18px;font:16px/1.7 system-ui,sans-serif;color:#193247}}h1{{font-size:1.85rem}}h2{{font-size:1.24rem;margin:1.8rem 0 .6rem}}th,td{{border-bottom:1px solid #d4dee6;padding:.45rem;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#f1f5f9}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}a{{color:#075775}}</style>
<main><h1>PPN-Affine 加入完整 IMU 时序后的测高表现</h1><p>ADVIO，同一批 3,257 个 16 秒窗口，23 条序列。三个学习模型的训练均排除确定性的 0.75 Hz 采样规则。</p>
<p>{summary_sentence('ppn','原版 PPN')}{summary_sentence('cnn','增强版 CNN')}</p>
<h2>原生及留出规则下的结果</h2>{results_table(primary)}
<p>每条序列内先分别计算三个种子的 RMSE，对种子求平均后再对 23 条序列等权平均。“同窗预测绝对变化”是同一物理区间在两次输入下预测高度差的平均绝对差值。间隔、首尾气压、参考高度差和 IMU 均相同，仅改变内部气压采样及对应规则描述值。</p>
<h2>配对比较</h2>{paired_table(primary)}
<p>负值表示时序 PPN 的指标较低。区间由整条序列配对重抽样 10,000 次得到，未作多重比较校正。</p>
<h2>逐种子结果</h2>{table(['种子','时序 PPN 原生（m）','时序 PPN 留出（m）','原版 PPN 留出（m）','增强 CNN 留出（m）','时序 PPN 同窗变化（mm）'],rows)}
<h2>先集成预测再计算指标</h2>{results_table(summary['ensemble'])}
<h2>实验条件</h2><p>时序 PPN 使用与增强版 CNN 相同的 34 维窗口特征和有序的 120×6 IMU 序列。单层单向 GRU 将三轴加速度和三轴角速度编码为 8 维，拼接为 42 维输入。原版 PPN 的尺度和漂移率输出、仿射校正公式、窗口与链段损失、按原生内部验证误差选模流程及局部残差增益 1 保持一致。双方使用相同输入的 CNN 和时序 PPN 仍各自沿用其架构、损失函数和检查点选择方法。</p>
<p>GRU 新增 384 个参数，扩展 PPN 第一层新增 512 个权重，合计增加 896 个。高度估计部分从 6,786 增到 7,682 个参数，比增强 CNN 少 94.7%。另有 65 个辅助方差头参数，不参与高度预测。这里只评估局部高度差和采样切换的稳定性，未测端侧延迟和能耗。此前的研究已评估过这批 ADVIO 序列，本次为同数据上的补充对照。</p>
<p><a href="results/paired_summary.csv">汇总数据</a> · <a href="results/paired_per_sequence.csv">逐序列数据</a> · <a href="results/independent_scores.json">指标复核</a> · <a href="run_code/protocol.json">实验方案</a></p></main></html>"""
(root/'results.html').write_text(html)
