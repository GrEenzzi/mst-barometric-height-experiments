"""Independent row-level cross-checks for the three reviewer experiments."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]; output=root/'results';archive=root.parent/'accuracy_upgrade'; stats={}
seeds={260730,20260731,314159}
# All jobs must finish as genuine CUDA runs, with a different file for each fit.
jobs=[json.loads(f.read_text()) for f in (root/'logs').glob('*.status.json')]
assert len(jobs)==60 and all(j['exit_code']==0 and 'cuda' in j['command'] for j in jobs)
for variant in ['unseen','scale_only','drift_only','cnn']:
    subset=[j for j in jobs if j['variant']==variant]
    assert {(j['fold'],j['seed']) for j in subset}=={(f,s) for f in range(5) for s in seeds}
    stats[variant+'_training_seconds']=[round(min(j['seconds'] for j in subset)),round(np.median([j['seconds'] for j in subset])),round(max(j['seconds'] for j in subset))]
# Compare individual original PPN and new and original CNN interval identities,
# endpoints, physics and labels, separately from the production evaluator.
key=['sequence_id','window_id','seed']; f=pd.read_parquet(output/'cnn/results/window_predictions.parquet');f=f.set_index(key).sort_index()
old=pd.read_parquet(archive/'results/final_locked/advio_predictions_evaluated.parquet',filters=[('sampling_view','=','native'),('requested_duration_s','=',16.)]);old=old.set_index(key).sort_index();assert f.index.equals(old.index) and not f.index.has_duplicates
for left,right,atol in [('delta_h_reference','reference_m',2e-6),('delta_h_physics','physics_prediction_m',2e-6),('window_start','window_start_s',1e-6),('window_end','window_end_s',1e-6)]:
    np.testing.assert_allclose(f[left],old[right],rtol=0,atol=atol)
# Replay unseen aggregation from per-window predictions for the unit gain.
u=pd.read_parquet(output/'unseen/scored_windows.parquet');assert len(u)==3*3257;assert u.set_index(key).sort_index().index.equals(old.index)
u=u.set_index(key).sort_index();np.testing.assert_allclose(u.reference_m,old.reference_m,atol=2e-6,rtol=0)
z=u.groupby(level=['sequence_id','window_id'])[['prediction_native_m','prediction_unseen_m','reference_m']].mean();q=pd.DataFrame({'native':(z.prediction_native_m-z.reference_m)**2,'held':(z.prediction_unseen_m-z.reference_m)**2,'shift':(z.prediction_native_m-z.prediction_unseen_m).abs()}).groupby(level='sequence_id').mean()
row=pd.read_csv(output/'unseen/paired_summary.csv').query("estimand=='ensemble' and analysis=='unit_gain'").iloc[0];np.testing.assert_allclose([np.sqrt(q.native).mean(),np.sqrt(q.held).mean(),q['shift'].mean()],[row.native_rmse_m,row.unseen_rmse_m,row.paired_prediction_mae_m],rtol=1e-8,atol=1e-8)
# Recompute the fairness contrast, paired by the same 23 sequences.
comparators={'fair_cnn_rmse_m':f.fair_cnn_m,'original_cnn_rmse_m':f.baseline_prediction_m,'ppn_rmse_m':old.prediction_m,'physics_rmse_m':old.physics_prediction_m};sq=pd.DataFrame({k:(val-old.reference_m)**2 for k,val in comparators.items()});byseq=np.sqrt(sq.groupby(level=['sequence_id','seed']).mean()).groupby(level='sequence_id').mean();published=pd.read_csv(output/'cnn/results/paired_by_sequence.csv').set_index('sequence_id');np.testing.assert_allclose(byseq,published.loc[byseq.index,byseq.columns],atol=2e-6,rtol=0)
diff=byseq.ppn_rmse_m-byseq.fair_cnn_rmse_m;index=np.random.default_rng(20261125).integers(0,len(diff),(10000,len(diff)));ci=np.quantile(diff.to_numpy()[index].mean(axis=1),[.025,.975]);stats['ppn_minus_fair_cnn']={'n_sequences':len(diff),'mean_m':float(diff.mean()),'paired_sequence_bootstrap95_m':ci.tolist(),'ppn_lower_count':int((diff<0).sum())};stats['paired_intervals_per_seed']=3257
comp=pd.read_csv(output/'components/summary/per_sequence.csv');assert len(comp)==5*23;expected={'full_anchor','full_no_anchor','scale_only','drift_only','fixed'};assert set(comp.variant)==expected
for name,t in comp.groupby('variant'):
    assert t.rmse16_native_m.notna().sum()==23 and t.vertical_ate_m.notna().sum()==22
    assert set(t.loc[t.vertical_ate_m.isna(),'sequence_id'])=={'advio-23'}
avg=comp.groupby('variant').mean(numeric_only=True);np.testing.assert_allclose(avg.loc['full_anchor',['rmse16_native_m','vertical_ate_m']],[.3741466058227179,.8025391820057554],rtol=1e-5);np.testing.assert_allclose(avg.loc['fixed',['rmse16_native_m','vertical_ate_m']],[.42193895390293427,.7762675426222475],rtol=1e-5);np.testing.assert_allclose(comp[comp.variant=='full_anchor'].sort_values('sequence_id').rmse16_native_m,comp[comp.variant=='full_no_anchor'].sort_values('sequence_id').rmse16_native_m,rtol=1e-7)
stats['provenance']='common native 16-s keys, endpoints, references, physical predictions, macro aggregations and published anchors verified';stats['statuses']={'checkpoints':60,'sequences_height':23,'sequences_fusion':22};stats['training_start_utc']=min(s['started_utc'] for s in jobs);stats['last_training_finish_utc']=max(s['finished_utc'] for s in jobs)
from datetime import datetime,timezone
stats['verified_utc']=datetime.now(timezone.utc).isoformat();(output/'independent_verification.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
