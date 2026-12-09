"""Pair previously locked local and trajectory outcomes by complete ADVIO sequence."""
from pathlib import Path
import os,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
archive=root.parent/'accuracy_upgrade'; output=root/'results/paired_diagnostics'; output.mkdir(exist_ok=True,parents=True)
r=pd.read_csv(archive/'accuracy_upgrade_per_sequence.csv',dtype={'seed':str}); h=r[(r.seed=='three_seed_mean_metric')&(r.sampling_view=='native')&(r.horizon=='16s')].set_index('sequence_id')[['rmse_m','physics_rmse_m']].copy()
f=pd.read_csv(archive/'results/final_locked/fusion_per_sequence.csv',dtype={'seed':str}); f=f[f.seed=='three_seed_mean_ate'].pivot(index='sequence_id',columns='method',values='vertical_ate_m'); f=f.rename(columns={'candidate':'ppn_ate_m','physics':'fixed_ate_m','vio_only':'vio_only_ate_m'})
assert len(h)==23 and len(f)==22 and set(h.index)-set(f.index)=={'advio-23'}
a=h.join(f); a['difference_rmse_m']=a.rmse_m-a.physics_rmse_m; a['difference_ate_m']=a.ppn_ate_m-a.fixed_ate_m;a.to_csv(output/'sequence_pairs.csv')
q=a.dropna(subset=['difference_ate_m']); d=a.difference_rmse_m
st=json.loads((archive/'accuracy_upgrade_statistics.json').read_text()); assert np.isclose(d.mean(),st['height_vs_physics']['mean_difference']) and np.isclose(q.difference_ate_m.mean(),st['fusion_vs_physics']['mean_difference'])
summary={'common_sequences':len(q),'both_improve_count':int(((q.difference_rmse_m<0)&(q.difference_ate_m<0)).sum()),'local_only_improves_count':int(((q.difference_rmse_m<0)&(q.difference_ate_m>=0)).sum()),'fusion_only_improves_count':int(((q.difference_rmse_m>=0)&(q.difference_ate_m<0)).sum()),'neither_improves_count':int(((q.difference_rmse_m>=0)&(q.difference_ate_m>=0)).sum()),'height_statistics_verified':st['height_vs_physics'],'fusion_statistics_verified':st['fusion_vs_physics'],'holm_adjusted_p_local':st['holm_adjusted_p'][0],'holm_adjusted_p_fusion':st['holm_adjusted_p'][1],'leave_one_sequence_out_mean_delta_range_m':[float(((d.sum()-d)/(len(d)-1)).min()),float(((d.sum()-d)/(len(d)-1)).max())]};(output/'paired_summary.json').write_text(json.dumps(summary,indent=2))
fig,(local,trajectory)=plt.subplots(1,2,figsize=(10.8,5.2),gridspec_kw={'width_ratios':[1.05,1]}); positions=np.arange(len(a)); colors=np.where(d<0,'#276882','#a85b34'); local.axhline(0,color='0.3',lw=.8);local.bar(positions,d,color=colors);local.set_xticks(positions[::2],[s[-2:] for s in a.index[::2]],fontsize=8);local.set_xlabel('ADVIO sequence');local.set_ylabel('PPN minus fixed 16-s RMSE (m)');local.set_title('(a) Local height, 23 sequences',loc='left');trajectory.scatter(q.difference_rmse_m,q.difference_ate_m,s=32,c='#276882',alpha=.85);trajectory.axhline(0,color='0.4',lw=.8);trajectory.axvline(0,color='0.4',lw=.8);trajectory.set_xlabel('PPN minus fixed 16-s RMSE (m)');trajectory.set_ylabel('PPN minus fixed fusion ATE (m)');trajectory.set_title('(b) Local and fusion outcomes, 22 sequences',loc='left');fig.tight_layout(pad=1.6);fig.savefig(output/'sequence_pairs.pdf',bbox_inches='tight');fig.savefig(output/'sequence_pairs.png',dpi=165,bbox_inches='tight');plt.close(fig);print(json.dumps(summary,indent=2))
