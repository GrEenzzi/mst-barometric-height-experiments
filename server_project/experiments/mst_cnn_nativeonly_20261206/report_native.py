"""Build a standalone Chinese report after the independent replay is available."""
from pathlib import Path
import sys,json,csv,html
from datetime import date
out=Path(sys.argv[1])
data=out/'results'
verification=json.loads((data/'independent_verification.json').read_text())
assert verification and (data/'complete.json').is_file()
with (data/'paired_summary.csv').open() as f:
    s={r['estimand']:{k:float(v) for k,v in r.items() if k!='estimand'} for r in csv.DictReader(f)}
r=s['mean_of_seed_metrics']
def table(h,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in h)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in a)+'</tr>' for a in rows)+'</tbody></table>'
def mean(r,k,mult=1):
    return f'{r[k]*mult:.4f}' if mult==1 else f'{r[k]*mult:.1f}'
def diff(r,k):
    return f'{r[k]*100:+.2f}'
def ci(r,k):
    return f'[{r[k+"_ci025"]*100:+.2f}, {r[k+"_ci975"]*100:+.2f}]'
def primary(r):
    return table(['模型和训练方式','原生采样 RMSE（m）','留出 0.75 Hz RMSE（m）','同窗预测平均绝对变化（mm）'],[
        ['A 原始 CNN，原生训练',mean(r,'a_native_rmse_m'),'—','—'],
        ['B 新增对照，34 维特征＋原生训练',mean(r,'b_native_rmse_m'),mean(r,'b_unseen_rmse_m'),mean(r,'b_shift_m',1000)],
        ['C5 34 维特征＋五种训练视图',mean(r,'c5_native_rmse_m'),'—','—'],
        ['C4 34 维特征＋四种训练视图，留出 0.75 Hz',mean(r,'c4_native_rmse_m'),mean(r,'c4_unseen_rmse_m'),mean(r,'c4_shift_m',1000)]])
def comparison(r):
    rows=[]
    for label,k in [
      ('原生精度，新增特征分支（B − A）','b_minus_a_native_rmse_m'),
      ('原生精度，在特征分支上加增强（C5 − B）','c5_minus_b_native_rmse_m'),
      ('原生精度，整套改动（C5 − A）','c5_minus_a_native_rmse_m'),
      ('原生精度，四视图增强（C4 − B）','c4_minus_b_native_rmse_m'),
      ('留出 0.75 Hz 精度，四视图增强（C4 − B）','c4_minus_b_unseen_rmse_m'),
      ('同窗预测绝对变化，四视图增强（C4 − B）','c4_minus_b_shift_m'),
      ('切换采样后的有符号 RMSE 变化，两模型之差（C4 − B）','c4_minus_b_delta_rmse_m')]:
        rows.append([label,diff(r,k),ci(r,k),f'{int(r[k+"_n_lower"])}/23'])
    return table(['配对比较','平均差（cm）','描述性 95% 区间（cm）','前者数值较低的序列'],rows)
seedrows=[]
for seed in [260730,20260731,314159]:
    t=s['seed_'+str(seed)]
    seedrows.append([seed,mean(t,'a_native_rmse_m'),mean(t,'b_native_rmse_m'),mean(t,'c5_native_rmse_m'),mean(t,'b_unseen_rmse_m'),mean(t,'c4_unseen_rmse_m')])
def describe(k, outcome, compare):
    v=r[k]; lo=r[k+'_ci025'];hi=r[k+'_ci975']
    return f'{compare}的{outcome}平均{"低" if v<0 else "高"} {abs(v)*100:.2f} cm，序列配对区间{("包含零" if lo<=0<=hi else "不包含零")}。'
lead=describe('b_minus_a_native_rmse_m','原生 RMSE','新增特征分支后，B 相对 A')+describe('c5_minus_b_native_rmse_m','原生 RMSE','加入五视图增强后，C5 相对 B')
hold=describe('c4_minus_b_unseen_rmse_m','留出规则 RMSE','同样未见 0.75 Hz 的 C4 相对 B')+describe('c4_minus_b_shift_m','同窗预测绝对变化','C4 相对 B')
style='body{max-width:1060px;margin:40px auto 75px;padding:0 20px;font:16px/1.66 system-ui,sans-serif;color:#192f40}h1{font-size:1.8rem}h2{font-size:1.24rem;margin-top:1.8rem}table{border-collapse:collapse;font-size:.96em;width:100%;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #c6d1da;padding:.4rem;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf3f7}a{color:#075775}.lead{border-left:3px solid #3b807f;padding:.6rem 1rem;background:#f0f7f6}.meta{color:#556572;font-size:.9rem}'
doc=f'''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CNN 特征与采样增强对照实验</title><style>{style}</style><main>
<h1>34 维特征和采样增强对 CNN 的影响</h1><p class="meta">ADVIO · 2026 年 12 月 6 日 · 五折、三个随机种子 · 23 条序列，3,257 个配对窗口</p>
<p class="lead">{lead} {hold}</p><p>与原始 CNN 相比，只在原生窗口上训练的特征分支模型将平均 RMSE 降低了 <strong>{(1-r["b_native_rmse_m"]/r["a_native_rmse_m"])*100:.1f}%</strong>。在这一比较中，多视图增强没有显示进一步降低 RMSE 的明确证据。对两种训练时均未见过 0.75 Hz 的模型，增强降低了同窗预测的平均绝对变化，幅度为 <strong>{(r["b_shift_m"]-r["c4_shift_m"])*1000:.2f} mm</strong>。</p>
<h2>主要结果</h2>{primary(r)}<p>各组均采用相同结构的 120 × 6 IMU 时序分支，模型分别训练。A 有 135,649 个可训练参数，B、C5、C4 均有 144,353 个。C5 的训练包含 0.75 Hz，不能用于评估未见过该采样规则时的表现。C4 使用原生、0.5 Hz、0.25 Hz 和随机稀疏化四种训练视图。横线表示该组合未纳入本次比较。</p>
<h2>同一批序列上的差值</h2>{comparison(r)}
<p>每个种子先在每条序列内计算窗口 RMSE，再对种子和序列等权平均。同窗预测变化先取每个窗口两次预测的绝对差；RMSE 变化为 0.75 Hz 减去原生的误差。两者分别反映预测对采样的依赖程度和相对参考值的精度。区间用 23 条完整序列配对重抽样 10,000 次，未作多重校正。</p>
<h2>逐种子局部 RMSE</h2>{table(['种子','A 原生（m）','B 原生（m）','C5 原生（m）','B 留出（m）','C4 留出（m）'],seedrows)}
<h2>先平均预测再计算指标</h2>{primary(s['ensemble'])}<p>此处先对同一窗口的三个模型预测取平均，再按序列评估，是对汇总方法的敏感性检查。</p>
<h2>如何解释</h2><p>从 A 到 B 加入了压力、时序、采样规则和惯性汇总特征，相应回归层增加了 8,704 个权重；这组对照不能把效果归于某一个特征。从 B 到 C 的比较固定了模型结构，并包含训练视图、相应的训练集归一化以及早停所选模型的综合影响。</p><p>B 仅用每折的原生训练窗口拟合归一化参数。训练中不变化的四个特征（气压异常比例、气压有效比例、时间覆盖、配置的采样规则）在验证和测试时也置零。保持压力端点、IMU 和参考高度差不变，仅改变窗口内的采样规则。五折共 15 份检查点均按原生内部验证集 RMSE 选择，冻结后才生成测试预测。该实验沿用已评估过的 ADVIO 序列，只评价这一种软件留样规则。</p>
<p><a href="results/paired_summary.csv">完整汇总</a> · <a href="results/paired_per_sequence.csv">逐序列结果</a> · <a href="results/independent_verification.json">独立复核记录</a> · <a href="run_code/protocol.json">实验方案</a></p></main></html>'''
(out/'results.html').write_text(doc)
