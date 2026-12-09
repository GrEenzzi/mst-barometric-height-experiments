"""Diagnostic replay of already sealed native estimates. Does not modify frozen checkpoints, archives or paired results."""
import argparse,sys,json,hashlib,os
from pathlib import Path
import numpy as np, pandas as pd,torch
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--cnn',type=Path,required=True);ap.add_argument('--blind',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--mode',choices=['sealed_precision','original_defaults'],required=True);a=ap.parse_args()
src=a.cnn/'src';sys.path.insert(0,str(src.resolve()))
import eval_advio as archived
import dataset_interval_sequence as data
import model_tian2026_cnn_bilstm as models
receipt=json.loads((a.blind/'blind_receipt.json').read_text())
assert sha(a.blind/'blind_predictions.parquet')==receipt['blind_predictions_sha256']
if a.mode=='sealed_precision':
 torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(2)
b=pd.read_parquet(a.blind/'blind_predictions.parquet');h=pd.read_csv(a.cnn/'results/advio_outer_test_predictions.csv',float_precision='round_trip')
_,seqs=data.load_advio_cache(); checked=[]
for rep in receipt['reports']:
 n=rep['fold'];_,_,test=data.fold_frames(n); test=test.reset_index(drop=True)
 dataset=data.SequenceDataset(test,seqs,data.ChannelNormalizer.from_json(a.cnn/f'normalization/fold{n}.json'))
 assert ah(dataset.sequences)==rep['native_normalized_imu_sha256'] and ah(dataset.physics)==rep['native_physics_float32_sha256'],('original cache and blind tensors differ',n)
 for run in rep['runs']:
  s=run['seed'];ck=torch.load(a.cnn/f'checkpoints/fold{n}_seed{s}.pt',map_location='cuda',weights_only=False)
  model=models.Tian2026CNNBiLSTMCF().cuda();model.load_state_dict(ck['model_state_dict']);yp=archived.predict(model,dataset,torch.device('cuda'))
  f=b[(b.fold==n)&(b.seed==s)].set_index('window_id').loc[test.window_id];q=h[(h.fold==n)&(h.seed==s)].set_index('window_id').loc[test.window_id]
  nr=max(abs(yp-f.a_native_m.to_numpy()));hr=max(abs(yp.astype(float)-q.baseline_prediction_m.to_numpy(float)))
  checked.append(dict(fold=n,seed=s,rows=len(test),max_abs_vs_sealed_m=float(nr),max_abs_vs_historical_m=float(hr),all_equal_sealed_at_float32=bool(np.array_equal(yp,f.a_native_m)),all_equal_historical_at_float32=bool(np.array_equal(yp,q.baseline_prediction_m.to_numpy(np.float32))),sha256=ah(yp)))
res=dict(mode=a.mode,device=torch.cuda.get_device_name(),cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,deterministic_cudnn=torch.backends.cudnn.deterministic,n_inputs_verified=len(b),blind_sha256=receipt['blind_predictions_sha256'],native_cache_input_tensors_exactly_equal=True,runs=checked,all_equal_to_sealed=all(c['all_equal_sealed_at_float32'] for c in checked),max_abs_vs_sealed_m=max(c['max_abs_vs_sealed_m'] for c in checked),max_abs_vs_historical_m=max(c['max_abs_vs_historical_m'] for c in checked),evaluator_sha256=sha(src/'eval_advio.py'),driver_sha256=sha(Path(__file__)))
a.out.write_text(json.dumps(res,indent=2)+'\n')
print(a.mode, 'same machine and original cache',res['all_equal_to_sealed'],res['max_abs_vs_sealed_m'],'historical',res['max_abs_vs_historical_m'])
if a.mode=='sealed_precision':assert res['all_equal_to_sealed']
