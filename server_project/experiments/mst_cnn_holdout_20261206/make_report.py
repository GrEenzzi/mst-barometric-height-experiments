"""Create a Chinese results report from independently checked holdout scores."""
import argparse
import csv
from html import escape
import json
from pathlib import Path


def report(directory):
    result = directory / "results"
    verification = json.loads((result / "independent_verification.json").read_text())
    complete = json.loads((result / "complete.json").read_text())
    assert complete["n_checkpoints"] == 15 and verification
    with (result / "paired_summary.csv").open() as f:
        rows = {v["estimand"]: {k: float(x) for k,x in v.items() if k != "estimand"} for v in csv.DictReader(f)}
    with (result / "paired_per_sequence.csv").open() as f:
        paired = [v for v in csv.DictReader(f) if v["estimand"] == "mean_of_seed_metrics"]
    primary = rows["mean_of_seed_metrics"]

    def table(headers, values):
        head = ''.join(f'<th scope="col">{escape(str(v))}</th>' for v in headers)
        body = ''.join('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in line)+'</tr>' for line in values)
        return '<table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table>'

    def models(row):
        data = []
        for key, name in (("cnn","增强版 CNN–BiLSTM"), ("ppn","PPN-Affine"), ("physics","固定测高公式")):
            if key == "physics":
                a = b = row["physics_rmse_m"]
                delta = shift = 0.
            else:
                a,b,delta,shift = (row[f"{key}_{m}"] for m in
                    ["native_rmse_m","unseen_rmse_m","delta_rmse_m","paired_prediction_mae_m"])
            data.append([name,f"{a:.4f}",f"{b:.4f}",f"{delta*1000:+.1f}",f"{shift*1000:.1f}"])
        return table(["模型","原生 RMSE（m）","0.75 Hz RMSE（m）","RMSE 变化（mm）","同窗预测平均绝对变化（mm）"],data)

    def interval(r,k,scale=1000):
        return f'[{r[k+"_ci025"]*scale:+.1f}, {r[k+"_ci975"]*scale:+.1f}]'
    comparisons=[]
    for ylabel,k in [
            ("CNN，0.75 Hz 减原生的 RMSE","cnn_delta_rmse_m"),
            ("PPN，0.75 Hz 减原生的 RMSE","ppn_delta_rmse_m"),
            ("原生 RMSE，CNN 减 PPN","cnn_minus_ppn_native_rmse_m"),
            ("0.75 Hz RMSE，CNN 减 PPN","cnn_minus_ppn_unseen_rmse_m"),
            ("0.75 Hz RMSE，CNN 减固定公式","cnn_minus_physics_unseen_rmse_m"),
            ("RMSE 的有符号变化，CNN 减 PPN","cnn_minus_ppn_delta_rmse_m"),
            ("同窗预测平均绝对变化，CNN 减 PPN","cnn_minus_ppn_paired_prediction_mae_m"),
        ]:
        v = primary[k]
        comparisons.append([ylabel,f"{v*1000:+.1f}",interval(primary,k)])
    seedtable = []
    for s in (260730,20260731,314159):
        r=rows[f"seed_{s}"]
        seedtable.append([s,f"{r['cnn_native_rmse_m']:.4f}",f"{r['cnn_unseen_rmse_m']:.4f}",
                          f"{r['cnn_delta_rmse_m']*1000:+.1f}",f"{r['cnn_paired_prediction_mae_m']*1000:.1f}"])
    count=sum(float(v["cnn_minus_ppn_unseen_rmse_m"])<0 for v in paired)
    k="cnn_minus_ppn_unseen_rmse_m"
    lower = primary[k+"_ci025"]; upper=primary[k+"_ci975"]
    direction = "低" if primary[k]<0 else "高"
    interpretation = "区间包含零，现有序列不足以确定两者的精度排序。" if lower<=0<=upper else "该描述性区间未跨零，其适用范围为本次确定性规则和 ADVIO 测试序列。"
    head = f'在完全留出的 0.75 Hz 规则下，增强版 CNN 的 RMSE 为 <strong>{primary["cnn_unseen_rmse_m"]:.4f} m</strong>，比同样留出后重训的 PPN-Affine {direction} {abs(primary[k])*100:.2f} cm。{interpretation}'
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>增强版 CNN 的 0.75 Hz 采样规则留出实验</title><style>
body{{font:16px/1.65 system-ui,sans-serif;max-width:1020px;margin:3rem auto;padding:0 1.2rem;color:#192f40}}
h1{{font-size:1.8rem}}h2{{font-size:1.22rem;margin-top:2.3rem}}table{{border-collapse:collapse;width:100%;margin:.5rem 0}}th,td{{border-bottom:1px solid #ccc;padding:.5rem .35rem;text-align:right;font-variant-numeric:tabular-nums}}th:first-child,td:first-child{{text-align:left}}th{{background:#f3f6f7}}a{{color:#224d68}}
</style><main><h1>增强版 CNN 的 0.75 Hz 采样规则留出实验</h1><p>{head}</p>
<h2>相同窗口上的精度与预测变化</h2>
{models(primary)}
<p>先在每个种子、每条序列内计算 RMSE，然后平均三个种子的指标，最后对 23 条序列等权平均。RMSE 变化取 0.75 Hz 减原生；同窗预测变化先对配对预测求绝对差，再在序列内及序列间求均值。固定公式只用首尾气压，两种视图给出的结果相同。</p>
<h2>配对差值</h2>
{table(["比较","差值（mm）","配对 95% 区间（mm）"],comparisons)}
<p>在 {count}/23 条序列上，增强版 CNN 在 0.75 Hz 视图的 RMSE 低于 PPN-Affine。区间采用完整序列配对重采样 10,000 次，为描述性区间，未作多重校正。</p>
<h2>逐种子 CNN 结果</h2>
{table(["种子","原生 RMSE（m）","0.75 Hz RMSE（m）","RMSE 变化（mm）","同窗预测平均绝对变化（mm）"],seedtable)}
<h2>先集成三个模型的预测再计分</h2>
{models(rows["ensemble"])}
<p>每个窗口先对三个种子的预测取平均，再计算序列 RMSE 和配对变化。这一行与上文的逐种子指标平均属于不同的汇总方式。</p>
<h2>实验条件与适用范围</h2>
<p>增强版 CNN–BiLSTM 保留 120×6 IMU 时序和 34 个窗口特征，共 144,353 个参数。五折、每折三个种子均重新训练。训练使用原生、0.5 Hz、0.25 Hz 和随机稀疏化。34 个标量的折内归一化使用训练序列的三种确定性/原生视图，不含 0.75 Hz；IMU 使用原生训练区间拟合的归一化。模型选择只用内层原生 16 秒序列宏平均 RMSE。</p>
<p>15 份检查点固定后，以同一批 3,257 个 ADVIO 原生窗口生成成对视图，保留各窗口的起点、终点、参考高度差和 IMU 序列。0.75 Hz 规则每个非空时间格保留最后一条气压观测，并保留原生首尾。切换视图也会将规则描述值从 −1 改为 0.75。此比较检验额外训练的模型对一种软件留样规则的响应。随机稀疏化可能产生相近的实际频率，历史研究已评估过这些 ADVIO 序列。PPN-Affine 采用此前相同留出协议的 15 份模型，主增益为 1。</p>
<p>归档含<a href="results/paired_summary.csv">完整汇总</a>、<a href="results/paired_per_sequence.csv">逐序列结果</a>及<a href="results/independent_verification.json">独立核验记录</a>。</p></main></html>"""
    (directory/"results.html").write_text(text)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    report(p.parse_args().directory)
